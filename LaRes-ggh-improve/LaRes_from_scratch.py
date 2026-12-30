"""
LaRes —— 无人工奖励初始化
"""


import copy
import os
import torch
import wandb

# 强制只用 CPU：LaRes 的网络很小，CPU 反而避免多进程与 CUDA 上下文冲突
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
# 限制各数学库的线程数为 1：
# 因为有 pop_size+1 个子进程并行训练，若每个进程再开多线程会严重争抢 CPU，反而更慢。
cpu_num = 1
os.environ ['OMP_NUM_THREADS'] = str(cpu_num)
os.environ ['OPENBLAS_NUM_THREADS'] = str(cpu_num)
os.environ ['MKL_NUM_THREADS'] = str(cpu_num)
os.environ ['VECLIB_MAXIMUM_THREADS'] = str(cpu_num)
os.environ ['NUMEXPR_NUM_THREADS'] = str(cpu_num)

torch.set_num_threads(cpu_num)
import numpy as np
import random
import time

from openai import OpenAI
from datetime import datetime

from arguments import get_args
import utils
from utils import env_wrapper, Worker,  reward_function_dict, parents_function_dict, input_dict, criteria_code_dict, task_description_dict
from sac import sac_agent, get_action_info, reward_recorder
from replay_buffer import replay_buffer

# 项目根目录（启动脚本时的当前工作目录）。prompt 模板与 logs 都基于它定位
Ares_ROOT_DIR = os.getcwd()

# ============================================================
# 【改进 1】奖励数值稳定性
# ============================================================
# 背景：观测到 LLM 生成的奖励函数输出可达 6.9e61 量级（见 open seed=1 日志），
#       原版用全局 mean/std 做尺度对齐，单个极端值即可使 std 失真 → 归一化后仍超界
#       → Q 值溢出 → 梯度 NaN → 网络崩溃。
# 措施 1 标准化后的奖励硬裁剪到 [-REWARD_CLIP, REWARD_CLIP]
#      2 尺度统计改用「分位数裁剪 + MAD」，对重尾分布稳健

REWARD_CLIP = 100.0          # 标准化后单条奖励的硬裁剪范围
ROBUST_PCTL = (1.0, 99.0)    # 分位数裁剪区间（%）
MAD_TO_STD = 1.4826          # MAD → 标准差的一致估计系数（正态分布下）


def robust_stats(values):
    """稳健估计 (中心, 尺度)：分位数裁剪 + 中位数绝对偏差(MAD)。

    相比 np.mean/np.std，MAD 的 breakdown point 为 50%（标准差为 0%），
    少数极端样本不会摧毁统计量。

    Args:
        values: 可迭代的奖励值序列。

    Returns:
        (center, scale): 中心与尺度。scale 恒 > 0，可直接作除数。
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0, 1.0
    if arr.size < 10:
        # 样本太少时 MAD 不可靠，退回常规估计（仍保证 scale > 0）
        return float(np.mean(arr)), max(float(np.std(arr)), 1e-6)

    lo, hi = np.percentile(arr, ROBUST_PCTL)
    clipped = np.clip(arr, lo, hi)
    center = float(np.median(clipped))
    scale = float(np.median(np.abs(clipped - center))) * MAD_TO_STD

    if scale < 1e-8:
        # 退化情形（绝大多数值相同）：MAD 会塌缩为 0，改用标准差并给下限
        scale = max(float(np.std(clipped)), 1e-6)
    # 最终保证：尺度必须是有限正数，可直接作为除数
    if not np.isfinite(scale) or scale <= 0:
        scale = 1e-6
    return center, scale


def safe_reward(value, mu_new, scale, mu_elite):
    """把个体原始奖励对齐到精英尺度，并做有限性与数值范围保护。

    Args:
        value: 奖励函数原始输出。
        mu_new: 该个体新奖励的中心。
        scale: 缩放系数（σ_elite / σ_new）。
        mu_elite: 精英奖励的中心（对齐目标）。

    Returns:
        float: 有限、且被裁剪到 ±REWARD_CLIP 的奖励值。
               若输入或结果非有限，返回 0.0（相当于丢弃该样本的奖励信号）。
    """
    try:
        v = float(value)
        s = float(scale)
        if not np.isfinite(v) or not np.isfinite(s):
            return 0.0
        out = (v - float(mu_new)) * s + float(mu_elite)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(out):
        return 0.0
    return float(np.clip(out, -REWARD_CLIP, REWARD_CLIP))
# ============================================================
# 到此为止
# ============================================================


# If necessary, config the OPENAI_BASE_URL
# 若使用中转/自建网关，取消下一行注释并填入 base url
# os.environ["OPENAI_BASE_URL"]=""
# ⚠️⚠️ 运行前必须替换成你自己的 API key ⚠️⚠️
# client = OpenAI(
#     api_key=os.environ.get("OPENAI_API_KEY"), 
#     base_url=os.environ.get("OPENAI_BASE_URL" or None),
# )
client = OpenAI(
    api_key="", 
    base_url="",
)

# 全局日志记录器：Reward_recorder 记录环境原始奖励，Success_recorder 记录成功率
Reward_recorder = reward_recorder(10)
Success_recorder = reward_recorder(10)

def file_to_string(filename):
    """读取文本文件为字符串（用于加载 prompt 模板）。"""
    with open(filename, 'r') as file:
        return file.read()

def _get_tensor_inputs(obs, args):
    """把单条 numpy 观测转成带 batch 维的 float32 张量（形状 (1, obs_dim)）。"""
    obs_tensor = torch.tensor(obs, dtype=torch.float32, device='cuda' if args.cuda else 'cpu').unsqueeze(0)
    return obs_tensor

def evluate(current_index, env, Nan_Net,  
            actor_net, args, buffer, 
            reward_function_pop, reward_input_name_pop, 
            responses_list, dir_path, LLM_iter, 
            reward_string_pop, project_name, Final_reward_scale, 
            Final_reward_mu_elite, Final_reward_mu_new):
    """
    让一个个体在环境里跑一个完整的 episode，并讲每一步都存入共享回放缓冲池

    Args：
        current_index: 当前正在采样的个体编号（用于判断报错归属）。
        env: 训练环境。
        Nan_Net: 已失效个体的索引列表（原地修改）。
        actor_net: 该个体的策略网络。
        args: 全局参数。
        buffer: 共享回放池。
        reward_function_pop: 所有个体的奖励函数。
        reward_input_name_pop: 每个奖励函数所需变量名列表。
        responses_list: 每个奖励函数对应的 LLM 原始回复（记录用，此处未使用）。
        dir_path: 日志目录。
        LLM_iter: 当前 LLM 进化轮次（此处未使用）。
        reward_string_pop: 奖励函数源码字符串（此处未使用）。
        project_name: 实验名（用于错误时保存 data.pkl 的路径）。
        Final_reward_scale: 每个奖励函数的缩放系数 σ_elite/σ_new。
        Final_reward_mu_elite: 精英奖励的均值（对齐目标位置）。
        Final_reward_mu_new: 每个新奖励函数的均值。

    Returns：
        tuple: (episode 的总原始奖励, 步数, 本回合数据列表, 是否成功)。
                若动作出现 NaN/Inf 或该个体自身奖励函数报错，返回 (None, None, None, None)。
    """
    ep_steps = 0
    ep_reward = 0
    done = False
    obs, _ = env.reset()
    s = time.time()

    data_list = []
    while not done:
        ep_steps += 1
        with torch.no_grad():
            obs_tensor = _get_tensor_inputs(obs, args)
            pi = actor_net(obs_tensor)
            # 采样动作（reparameterize=False => 不走梯度，纯交互）
            action = get_action_info(pi, cuda=args.cuda).select_actions(reparameterize=False)
            action = action.cpu().numpy()[0]

            # 数值发散检测：动作出现 NaN/Inf 说明该个体已经崩了
            if np.isnan(action).any() or np.isinf(action).any():
                print(pi)
                print(action)
                print("Action contains NaN values.")
                return None, None, None, None

        # input the actions into the environment
        # action 是 [-1,1] 的归一化值，乘上 action_space.high 映射到真实动作范围
        obs_, reward, done, info = env.step(env.action_space.high * action)
        # 取出环境全部原始变量 —— 这是让"奖励函数可以引用任意物理量"的关键
        org_info = env._env.get_dict()
        Reward_recorder.add_rewards(reward)
        ep_reward += reward
        other_rewards= []

        # 对每一个奖励函数，算这条转移的奖励
        for index_index, rf in enumerate(reward_function_pop):
            if index_index in Nan_Net:
                # 已失效的个体：填 0 占位，保证 reward_list 长度与个体数一致
                other_rewards.append(0.0)
                continue
            # 按奖励函数声明的形参名，从 org_info 逐个取变量
            input = []
            for name in reward_input_name_pop[index_index]:
                input.append(org_info[name])
            # 用 while True 包一层（只执行一次）：原意是"出错可重试"，
            # 当前实现里出错即 break，等价于 try/except
            while True:
                try:
                   # other_rewards.append(rf(*input)[0]*Final_reward_scale[index_index])

                    # ★ 奖励尺度对齐：标准化后对齐到精英奖励的分布
                    
                    # 【改进 1】对齐后做有限性检查 + 硬裁剪
                    other_rewards.append(safe_reward(rf(*input)[0], Final_reward_mu_new[index_index], Final_reward_scale[index_index], Final_reward_mu_elite))

                    break
                except Exception as e:

                    if index_index == current_index:
                        # 正在采样的这个个体自己奖励函数报错 => 整个个体作废，本回合丢弃
                        if index_index not in Nan_Net:
                            Nan_Net.append(index_index)
                        return None, None, None, None
                    else:
                        # 别人的奖励函数报错：只标记它，不影响本次采样
                        if index_index not in Nan_Net:
                            Nan_Net.append(index_index)
                    other_rewards.append(0.0)
                    # 保存导致报错的观测，便于事后复现调试
                    with open('./logs/' + project_name + '/data.pkl', 'wb') as f:
                        pickle.dump([org_info], f)
                    stdout_str = str(e)
                    break

        # store the samples
        # 写入共享池：org_info 让未来可以对这条数据重新打标签
        buffer.add(org_info, obs, action, other_rewards, obs_, float(done))
        # 同时复制一份，稍后要发给子进程
        data_list.append(copy.deepcopy(([], obs, action, other_rewards, obs_, float(done))))
        # reassign the observations
        obs = obs_
        if done:
            Reward_recorder.start_new_episode()
            Success_recorder.add_rewards(info['success'])
            Success_recorder.start_new_episode()
    print("time cost", (time.time()-s)/ep_steps)
    return ep_reward, ep_steps, data_list, info['success']

def get_LLM_reward_function(sample_size, model, messages, temperature):
    """
    调用 LLM 并返回多个候选回复

    
    方法：用 OpenAI 的 n 参数一次请求 k 条。
    注意：由于部分模型/网关不支持大的 n，这里做了自适应的降级，连续失败超过 10 次就把 chunk_size 减半重试，直到降到 1

    
    Args：
        sample_size: 总共需要多少条回复。
        model: 模型名。
        messages: chat 格式的消息列表。
        temperature: 采样温度（1.0 => 鼓励多样性，这对"进化"很重要）。

    Returns：
        tuple: (choices 列表, prompt token 数, completion token 数, 总 token 数)
    """
    total_samples = 0
    # 累积 token 用量，用于监控成本
    total_token = 0
    total_completion_token = 0
    prompt_tokens = 0

    # chunk_size = sample_size
    chunk_size = 1  # 因为 deepseek 只支持 1
    responses = []

    while True:
        if total_samples >= sample_size:
            break

        response_cur = None
        for attempt in range(20):   # 由 1000 改为 20
            try:
                # 一次请求产生 chunk_size 条候选
                response_cur = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    n=chunk_size
                )
                # total_samples += chunk_size   更改
                total_samples += len(response_cur.choices)
                break
            # except Exception as e:
            #     # 失败次数多了以后降低批量大小（常见于"n 过大"或限流）
            #     if attempt >= 3:    # 由 10 改 3
            #         chunk_size = max(int(chunk_size / 2), 1)
            #         print("Current Chunk Size", chunk_size)
            #     print(f"Attempt {attempt + 1} failed with error: {e}")
            #     time.sleep(2)   # 由 1 改 2
            # 以下代码为修改后的，因为中转站的负载比较大，所以采用线性回避
            except Exception as e:
                err_str = str(e)
                # 仅当错误是"n 不被支持"时才降级批量，避免限流时把 n 一路降到 1
                if attempt >= 3 and chunk_size > 1 and ("n" in err_str and ("invalid" in err_str.lower() or "400" in err_str)):
                    chunk_size = max(int(chunk_size // 2), 1)
                    print("Current Chunk Size", chunk_size)
                print(f"Attempt {attempt + 1} failed with error: {e}")
                # 429 / 限流 / 负载饱和：退避更久，用线性增长避免把中转站打爆
                if "429" in err_str or "负载" in err_str or "rate" in err_str.lower():
                    wait_s = min(5 * (attempt + 1), 60)
                else:
                    wait_s = 2
                print(f"  等待 {wait_s}s 后重试…")
                time.sleep(wait_s)
        # 原版：
        # if response_cur is None:
        #     print("Error：代码因失败尝试次数过多而终止！")
        #     exit()
        # 尝试 6（1）：
        if response_cur is None:
            # 不再 exit()：模型下架/限流不应让整个训练归零
            print("⚠️ LLM 连续失败（模型下架/限流），本轮放弃，返回已收集结果")
            break

        responses.extend(response_cur.choices)
        # 累计 token 用量，用于成本监控
        prompt_tokens += response_cur.usage.prompt_tokens
        total_completion_token += response_cur.usage.completion_tokens
        total_token += response_cur.usage.total_tokens

    return responses, prompt_tokens, total_completion_token, total_token
        
import logging
logging.basicConfig(filename='error.log', level=logging.ERROR)

import re
import ast
import subprocess

def get_reward_functions(dir_path, LLM_iter, args, 
                         temp_org_info, suggestions, initial_system, 
                         initial_user, task, input_dict_string, 
                         code_output_tip , RL_best=False, provided_response = None, 
                         code_feedback = None, real_num = 5):
    """
    调用 LLM 生成 ‘real_num’ 个 “经过验证可用” 的奖励函数

    方法：
        1 拼 prompt
        2 调用 LLM，一次生成 2 * real_num 条（因为可能有一半因为格式/报错被丢弃）
        3 用正则将代码从 Markdown 中抠出来
        4 截断到第一个 def 后（去除 LLM 的寒暄与解释）
        5 拼上前缀（import...）写成临时 .py 文件
        6 将 test_generate_code.py 追加到末尾，用 “独立子进程” 运行（防止污染主循环）
        7 只有输出含 “Sucess!” 的才算通过；解析出 compute_reward 的形参名
        8 全部通过后，用主进程里的 exec() 定义函数，并做一次真实输入复核

    Args：
        dir_path: 实验日志目录（临时文件、响应记录都写这里）。
        LLM_iter: 当前第几轮 LLM 进化（用于文件命名）。
        args: 全局参数（需要 args.model）。
        temp_org_info: 初始探索得到的真实 org_info 列表，用于验证函数可运行。
        suggestions: 历史参数（未使用）。
        initial_system: system prompt 模板。
        initial_user: user prompt 模板。
        task: 任务描述。
        input_dict_string: 可用变量说明（JSON 字符串）。
        code_output_tip: 输出格式约束。
        RL_best: 是否使用"人工奖励"反馈模板（from_scratch 版本不使用）。
        provided_response: 父代奖励函数的 LLM 原始回复（作为继承起点）。
        code_feedback: 上一代训练表现反馈文本。
        real_num: 需要成功生成多少个奖励函数。
    
    Returns：
        tuple: (reward_function_pop, reward_input_name_pop, reward_string_pop, response_list)
                分别是：函数对象列表、形参名列表、源码字符串列表、LLM 原始回复列表
    """
    reward_function_pop = []
    code_string_list = []
    namespace= {}
    get_res_try_num = 0
    reward_string_pop = []
    response_list =[]

    """==================== 1 构造对话历史 ===================="""
    if RL_best:
        # 带反馈的版本：system + user(任务描述/格式/变量) + 训练反馈 + 输出约束
        messages = [{"role": "system", "content": initial_system}, {"role": "user", "content": initial_user.format(
            task=task,
            reward_function_format=reward_function_format,
            input_dict_string=input_dict_string) + "\n" + code_feedback + "\n" + code_output_tip}]
    else:
        # 首次生成（尚无反馈）
        messages = [{"role": "system", "content": initial_system}, {"role": "user", "content": initial_user.format(
            task=task,
            reward_function_format=reward_function_format,
            input_dict_string=input_dict_string) +  "\n" + code_output_tip}]
    if provided_response is not None:
        # 把父代代码当作 assistant 历史回复追加，再让 LLM 在其基础上改进
        messages.extend([{"role": "system", "content": provided_response}, {"role": "user", "content": code_feedback + "\n" + code_output_tip}])
    try_num = 1
    success_num = 0

    """==================== 2-7 循环生成直到 real_num 个可用函数 ===================="""
    # 原版
    # while True:
    #     if success_num == real_num:
    #         break
    # 尝试 6（2）：
    # 防止 LLM 持续无返回时无限空转烧 API
    consecutive_empty = 0
    MAX_LOOP = 50
    loop_count = 0
    while True:
        if success_num == real_num:
            break
        loop_count += 1
        if loop_count > MAX_LOOP:
            print(f"⚠️ 已循环 {MAX_LOOP} 轮仍未凑齐 {real_num} 个可用奖励函数，放弃本次进化")
            break
        # 原版
        # 调用 get_LLM_reward_function 得到 2 * real_num 条回复
        # responses, prompt_tokens, total_completion_token, total_token = get_LLM_reward_function(real_num*2, args.model, messages, 1.0)
        # 尝试 6（3）
        responses, prompt_tokens, total_completion_token, total_token = get_LLM_reward_function(real_num*2, args.model, messages, 1.0)

        # LLM 完全无返回：连续 3 次就放弃本轮，避免空转烧 API
        if len(responses) == 0:
            consecutive_empty += 1
            print(f"⚠️ LLM 无返回 ({consecutive_empty}/3)")
            if consecutive_empty >= 3:
                print("⚠️ 连续 3 次无返回，放弃本次进化")
                break
            continue
        consecutive_empty = 0


        # 对于各个候选依次进行处理
        for iiii in range(len(responses)):
            response_cur = responses[iiii].message.content

            if not response_cur or not response_cur.strip():    # ← 新增
                print("空回复，跳过")                            # ← 新增
                continue                                        # ← 新增

            print(f"当前尝试生成次数：{try_num}", prompt_tokens, total_completion_token, total_token)
            try_num += 1
            """==================== 3 依次尝试几种常见的代码包裹格式 ===================="""
            patterns = [r'```python(.*?)```', r'```(.*?)```', r'"""(.*?)"""', 
                        r'""(.*?)""', r'"(.*?)"',]
            for pattern in patterns:
                code_string = re.search(pattern, response_cur, re.DOTALL)
                if code_string is not None:
                    code_string = code_string.group(1).strip()
                    break
            code_string = response_cur if not code_string else code_string  # 如果没用包裹，就直接使用原文

            """==================== 4 截断到第一个 def 后（去除 LLM 的寒暄与解释） ===================="""
            lines = code_string.split("\n")
            for i, line in enumerate(lines):
                if line.strip().startswith("def "):
                    code_string = "\n".join(lines[i:])
                    break  # Add this break statement
        
            """==================== 5 补上依赖导入前缀，形成可独立运行的模块 ===================="""
            code = "import numpy as np" + '\n' + "import reward_utils" + '\n'  + "from reward_utils import *" + '\n'+ code_string
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            temp_file_path = dir_path + "/" + timestamp + '_generated_code.py'

            # 读取测试脚本（它会在结尾调用 compute_reward 并检查返回值类型）
            with open('./test_generate_code.py', 'r') as f:
                test_code = f.read()
            with open(temp_file_path, 'w', encoding='utf-8') as f:
                # 头部 insert sys.path，使临时文件也能 import 到项目根目录的 reward_utils
                head = "import os" + "\n" +  "import sys" + "\n" + "current_dir = os.path.dirname(os.path.abspath(__file__))" + "\n" + """parent_dir = os.path.abspath(os.path.join(current_dir, "../../"))""" + "\n" + "sys.path.insert(0, parent_dir)" + "\n"

                f.write(head)
                f.write(code)
                f.write("\n# Test code appended\n")
                f.write(test_code)
            filter_filepath =  dir_path +  f"/RF_{get_res_try_num}_response.txt"

            """==================== 
            6 将 test_generate_code.py 追加到末尾，用 “独立子进程” 运行（防止污染主循环） 
            ===================="""
            # -u 关闭输出缓冲，保证子进程崩溃时也能拿到已打印内容
            with open(filter_filepath, 'w') as f:
                process = subprocess.Popen(['python', '-u', temp_file_path, dir_path + "/" + "data.pkl"], stdout=f, stderr=f)
            process.communicate()
            with open(filter_filepath, 'r') as f:
                stdout_str = f.read()
            print(stdout_str)

            """==================== 7 判定：只有打印了 "Success!" 才算通过 ===================="""
            if "Success!" not in stdout_str:
                print("Fail ", iiii , stdout_str)
                continue
            else:
                # 保存 LLM 原始回复（便于回溯 prompt 效果）
                response_txt = dir_path + "/" + "Iter_" + str(LLM_iter) + "_Response_" + str(success_num) + ".txt"
                with open(response_txt, 'w', encoding='utf-8') as f:
                    f.write(response_cur)
                # 按 "def ... 到下一个 def" 切分出各个函数
                pattern = r"(def\s+\w+\s*\(.*?\):[\s\S]*?)(?=\ndef\s|\Z)"
                matches = re.findall(pattern, code_string, re.DOTALL)
                response_list.append(response_cur)
                for i, match in enumerate(matches, 1):
                    # 只保留 compute_reward（_gripper_caging_reward 等辅助函数一并保留在 code 里）
                    if "def compute_reward" in match.strip():
                        code_1 =  match.strip()
                reward_string_pop.append([code_1])
                code_string_list.append(code)
            pattern = r"Conclusion:\s*(.*)"
            match = re.search(pattern, response_cur)

            # 把该奖励函数的完整模块源码存档，便于复现
            temp_file_path = dir_path + "/" +  "Iter_"+str(LLM_iter)+"_Reward_Code_" + str(get_res_try_num) + ".py"
            with open(temp_file_path, 'w', encoding='utf-8') as f:
                f.write(code)
            get_res_try_num += 1
            success_num += 1
            if success_num == real_num:
                break

    """==================== 8 在主进程里真正定义这些函数，并解析形参名 ===================="""
    reward_input_name_pop = []
    for index, code_string in enumerate(code_string_list):
        # 在独立命名空间中执行源码，得到可调用的 compute_reward
        namespace[str(index)] = {}
        exec(code_string, namespace[str(index)])

        tree = ast.parse(code_string)

        input_name = None
        # 用 AST 解析函数签名 —— 形参名决定了运行时从 org_info 取哪些键
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                function_name = node.name
                reward_args = [arg.arg for arg in node.args.args]
                if function_name == "compute_reward":
                    input_name = reward_args
        reward_input_name_pop.append(input_name)
        input = []
        # 用一批真实 org_info 复核一次（temp_org_info[5] 是第 6 条真实观测）
        for name in input_name:
            input.append(temp_org_info[5][name])
        print("Get input")
        res = namespace[str(index)]["compute_reward"](*input)
        print("Recheck ", res)
        reward_function_pop.append(namespace[str(index)]["compute_reward"])
    return reward_function_pop, reward_input_name_pop, reward_string_pop, response_list

from scipy.stats import beta

class ThompsonSampling:
    """
    Thompson Sampling：用 Beta-Bernoulli 后验决定 “这一轮该让哪个个体去采样”

    方法：
        * 将每个个体看作一个臂，成功记 successes、失败记 failures
        * 后验取 Beta(1 + Σsuccess, 1 + Σfailure)，先验 Beta(1,1) 即均匀分布
        * 每次选择时从每个臂的后验各采样一次，选采样值最大的那个
        * 成功后验右移（成功率上升 → 更常被选），失败后验左移（更少被选）
    
    滑动窗口：
        只统计最近若干次交互，这样个体表现变差时能迅速降低其被选概率，适应奖励函数被 LLM 改写后的非平稳性
    """
    def __init__(self, n_arms, windows_length):
        """
        初始化 n_arms 个臂的统计量

        Args：
            n_arms: 臂数（= 种群大小）
            c: 历史参数（当前 Beta 先验固定为 (1,1)，未使用）(已删除)
            windows_length: 滑动窗口长度，只保留最近这么多次的成败记录
        """
        self.n_arms = n_arms
        # self.c = c
        self.successes = []
        self.failures = []
        self.windows_length = windows_length
        for i in range(n_arms):
            # 初始各放一个 0（空记录），保证 sum 为 0 => 先验 Beta(1,1)
            self.successes.append([0])
            self.failures.append([0])

    def select_arm(self, Nan_Net):
        """
        按后验采样选出一个臂。

        Args：
            Nan_Net: 已失效个体索引；这些臂被赋予极小值，确保不会被选中。

        Returns：
            int: 被选中的臂下标。
        """
        # 从每个臂的 Beta 后验各采一个样
        sampled_theta = [beta.rvs(1 + np.sum(self.successes[i]), 1 + np.sum(self.failures[i])) for i in
                         range(self.n_arms)]
        for index, value in enumerate(sampled_theta):
            # 失效个体：用一个大负数"屏蔽"，等价于从候选里剔除
            if index in Nan_Net:
                sampled_theta[index] = -1000000000
        return np.argmax(sampled_theta)

    def get_scores(self):
        """
        仅采样不选择，用于日志观察各臂当前的"得分"分布。

        Returns:
            list[float]: 各臂的后验采样值。
        """
        sampled_theta = [beta.rvs(1 + np.sum(self.successes[i]), 1 + np.sum(self.failures[i])) for i in
                         range(self.n_arms)]
        return sampled_theta

    def update(self, chosen_arm, reward):
        """
        根据本次结果更新被选中臂的统计量。

        Args:
            chosen_arm: 本次交互的臂下标。
            reward: 该回合的成功率（0 或 1）；> 0.5 视为成功。
        """
        if reward > 0.5:
            self.successes[chosen_arm].append(1)
            # 滑动窗口：只保留最近 windows_length 条
            self.successes[chosen_arm] = self.successes[chosen_arm][-self.windows_length:]
        else:
            self.failures[chosen_arm].append(1)
            self.failures[chosen_arm] = self.failures[chosen_arm][-self.windows_length:]

import pickle
import math
import multiprocessing as mp
if __name__ == '__main__':
    args = get_args()   # 调用 argument.py 中的方法：解析并在全局构建训练所需的全部命令行参数

    """==================== 环境设置 ===================="""
    # 构建环境
    # name = "From_Scratch_"+ str(args.model)+"_TS_"+str(args.windows_length) +"_win_rate_Q_Pi_Net_mean_std_scale_distance_1.0_fixed_elite_num_"+str(args.elite_num)+"_Inner_Loop_"+str(args.inter_loop_freq)+"_Buffer_transfer_"+str(args.buffer_transfer)+"_No_sugg_"+ str(args.model)+"_Right_"+str(args.Type)+"_ARes_"+str(args.LLM_freq)+"_SAC_Env_"+ str(args.pop_size) + "_" + str(args.batch_size) + "_" + str(args.env_name) + "_steps_" + str(args.total_timesteps)
    name = "From_Scratch_"+ str(args.model)+"_TS_"+str(args.windows_length) +"_win_rate_Q_Pi_Net_mean_std_scale_distance_1.0_fixed_elite_num_"+str(args.elite_num)+"_Inner_Loop_"+str(args.inter_loop_freq)+"_Buffer_transfer_"+str(args.buffer_transfer)+"_No_sugg_"+ str(args.model)+"_ARes_"+str(args.LLM_freq)+"_SAC_Env_"+ str(args.pop_size) + "_" + str(args.batch_size) + "_" + str(args.env_name) + "_steps_" + str(args.total_timesteps)
    our_wandb = wandb.init(project="Ares-MetaWorld-v2", name=name)
    # 加上 seed 前缀，保证不同种子的 run 不覆盖
    name  = str(args.seed) + "_" + name
    # env = TASKS[args.env_name]()
    if not os.path.exists("./logs/" + name):
        os.makedirs("./logs/" + name)
    # 训练环境（种子 = args.seed）
    env = utils.make_metaworld_env(args, args.seed)
    #env = TASKSa[args.env_name](random_init=args.random_init, obs_type=args.obs_type)
    env = env_wrapper(env, args)
    # create the eval env
    # eval_env = TASKS[args.env_name]()
    # ★ 评估环境用 seed + 100，与训练环境分开 —— 避免评估状态污染训练、也让评估更公平
    eval_env = utils.make_metaworld_env(args, args.seed + 100)
    eval_env = env_wrapper(eval_env, args)
    # set seeds
    # 三个随机源统一播种，保证实验可复现
    np.random.seed(args.seed)
    random.seed(args.seed)
    # set the seed of torch
    torch.manual_seed(args.seed)
    if args.cuda:
        torch.cuda.manual_seed(args.seed)

    """==================== 加载 prompt 模板 ===================="""
    prompt_dir = f'{Ares_ROOT_DIR}/utils/no_init_prompts'   # 无人工奖励初始化的提示词目录
    initial_system = file_to_string(f'{prompt_dir}/initial_system.txt')
    code_output_tip = file_to_string(f'{prompt_dir}/new_code_output_tip.txt')
    code_feedback = file_to_string(f'{prompt_dir}/code_feedback.txt')
    initial_user = file_to_string(f'{prompt_dir}/new_initial_user.txt')
    # ---- 任务配置（新增任务就改这 4 个字典，见 README「Adding New Tasks」）----
    # 注：这些字典定义在 main 里而不是 utils.py，是 from_scratch 版本的写法；with_init 版本把它们统一放在 utils.py 中。
    task_description_dict = {
        "window-close-v2": "Control the robotic arm to close the window",
        "window-open-v2": "Control the robotic arm to open the window",
        "button-press-v2": "Control the robotic arm to press the button",
        "door-close-v2": "Control the robotic arm to close the open door",
        "drawer-open-v2": "Control the robotic arm to open the drawer"
    }
    # reward_function_format_dict：告诉 LLM "奖励函数应该长什么样"（函数签名 + 返回格式）——
    # ⚠️ 这是硬约束：形参名必须来自下面 input_dict 里声明的变量，因为运行时是按【形参名】去 org_info 里取值的。
    reward_function_format_dict = {
        "window-close-v2": """    def compute_reward(tcp, obj, target, actions):        
        ...
        return reward, reward_component_dict""",

        "window-open-v2": """    def compute_reward(tcp, obj, target, actions):        
        ...
        return reward, reward_component_dict""",

        "button-press-v2": """    def compute_reward(tcp, init_tcp, target_pos, current_pos, action):
        ...
        return reward, reward_component_dict""",

        "door-close-v2": """    def compute_reward(  actions, tcp, target, obj, obj_init_pos, hand_init_pos):
        ...
        return reward, reward_component_dict""",

        "drawer-open-v2": """    def compute_reward(handle, _target_pos, gripper, init_tcp, actions):        
        ...
        return reward, reward_component_dict"""
    }

    reward_function_format = reward_function_format_dict[args.env_name]

    # criteria_code_dict：成功判定的说明（from_scratch 里与任务描述同义，因为不给 LLM 看人工 success 代码，只给自然语言目标）
    criteria_code_dict = {
        "window-close-v2": "Control the robotic arm to close the window",
        "window-open-v2": "Control the robotic arm to open the window",
        "button-press-v2": "Control the robotic arm to press the button",
        "door-close-v2": "Control the robotic arm to close the open door",
        "drawer-open-v2": "Control the robotic arm to open the drawer"
    }

    # input_dict：可用变量及其含义（JSON 形式）。
    # ⚠️ 这里的键名必须与 env._env.get_dict() 的返回键完全一致。
    input_dict = {
        "window-close-v2": """{"tcp": "Position of the robotic arm",
            "obj": "Position of the window handle",
            "target": "Target position the window should move to",
            "actions": "Actions taken"}""",

        "window-open-v2": """{"tcp": "Position of the robotic arm",
            "obj": "Position of the window handle",
            "target": "Target position the window should move to",
            "actions": "Actions taken"}""",
            
        "button-press-v2": """{
            "tcp": "Position of the robotic arm",
            "init_tcp": "Initial position of the robotic arm",
            "target_pos": "Target position of the button",
            "current_pos": "Current position of the button",
            "action": "The selected action"}""",

        "door-close-v2": """{
              "actions": "The selected actions",
              "tcp": "Position of the robotic arm",
              "target": "Target position",
              "obj": "Current position of the door",
              "obj_init_pos": "Initial position of the door",
              "hand_init_pos": "Initial position of the door handle"
            }""",

        # "drawer-open-v2": """{
        #     "handle": "Position of the handle", 
        #     "_target_pos": "drawer target position",
        #     "gripper": "Position of the gripper", 
        #     "actions": "the selected action",
        #     "init_tcp": "Initial position of the robotic arm"
        #     }"""  # LLM 并不知道 actions 是 4 维连续变量，所以可能会导致 if actions == 'grasp' 恒假代码 → 奖励恒为 0 → 除零崩溃
        # 更改如下：
        "drawer-open-v2": """{
            "handle": "Position of the drawer handle, numpy array of shape (3,), e.g. [-0.016, 0.73, 0.09]",
            "_target_pos": "Target position of the drawer, numpy array of shape (3,), e.g. [-0.016, 0.54, 0.09]",
            "gripper": "Position of the gripper, numpy array of shape (3,), e.g. [0.006, 0.60, 0.19]",
            "actions": "Continuous action vector, numpy array of shape (4,), each element in [-1,1]. NOT a string label and NOT a discrete action name. Use numeric operations only.",
            "init_tcp": "Initial position of the robotic arm, numpy array of shape (3,)"
            }"""
    }

    task_description = task_description_dict[args.env_name]
    criteria_code_string =  criteria_code_dict[args.env_name]
    input_dict_string = input_dict[args.env_name]
    initial_system = initial_system

    # sac_trainer 即 "RL 个体"（index = pop_size）：固定使用环境原始奖励，提供一个不随 LLM 进化而漂移的稳定参照
    sac_trainer = sac_agent(args.model, args.env_name, env, eval_env, args, our_wandb)

    global_timesteps = 0

    """
    第 0 步：初始探索

    目的：拿到一批 “真实观测” temp_org_info，用以给 LLM 展示真实数值范围以及验证奖励函数代码能否跑通
    """
    temp_org_info = sac_trainer._initial_exploration(exploration_policy=args.init_exploration_policy)
    print(temp_org_info[0])
    # print(temp_org_info[10])
    with open('./logs/'+name+'/data.pkl', 'wb') as f:
        pickle.dump(temp_org_info, f)

    use_LLM_for_Reward_search_freq = args.LLM_freq

    LLM_generate_num = 0

    memory_path = "./logs/"+ name + "/memory.pkl"
    model_path = "./logs/" + name + "/"

    # ------ 进程间通信 ------
    manager = mp.Manager()  # 进程间使用 Manager 提供的共享容器进行通信
    queue = manager.Queue(args.pop_size + 1)    # 队列容量 = 个体数 + 1（每个个体每轮回传一次）
    parameters = manager.dict() # parameters[p_id] = 主程序下发给子进程的指令元组

    # ------ 构建 EA 种群（个体 = 一套 SAC 网络与优化器） ------
    pop = []
    for _ in range(args.pop_size):
        pop.append(sac_agent(args.model, args.env_name, env, eval_env, args, our_wandb))
    # all_individual 决定有多少个 Worker 子进程被创建。
    # from_scratch 版本：RL 个体（sac_trainer）【不】进入 all_individual，
    #   所以 sac_trainer 的网络始终只在主进程里、只用于采样与评估，不接受梯度更新。
    #   这样它就是一个"原始奖励基线"；其 out={} 行是原仓库保留的写法。
    all_individual =  pop   #+  [sac_trainer]

    """
    第 1 步：让 LLM 生成初始的 pop_size 个奖励函数（此时无训练反馈）

    实现：使用 get_reward_functions 
    """
    reward_function_pop, reward_input_name_pop, reward_string_pop, responses_list = get_reward_functions("./logs/" + name , LLM_generate_num, args, temp_org_info, None, initial_system, initial_user, task_description, input_dict_string, code_output_tip)

    """
    第 2 步：采 init_exploration_steps 步，将数据存入共享回访池
    """
    All_buffer = replay_buffer(args.buffer_size)
    previous_print = 0
    previous_LLM = 0
    sac_trainer._initial_exploration_and_store(All_buffer, reward_function_pop, reward_input_name_pop, exploration_policy=args.init_exploration_policy)

    """
    第 3 步：启动全部训练子进程
    """
    worker_pop = []
    for p_id in range(len(all_individual)):

        # Worker() 是 utils.py 中的方法
        wok = Worker(All_buffer, p_id, args.buffer_size, memory_path, model_path, args.target_update_interval,  args.seed, parameters, queue, args.model, args.env_name, env, eval_env, args)
        worker_pop.append(wok)
        wok.start()

    # ------ 主循环状态变量 ------
    update_model_flag = 0          # 1 = 本轮刚做过 LLM 进化，子进程需装载精英模型
    best_log_alpha = None          # 精英个体的温度参数，随指令下发
    global_best_index_num = -1     # 精英个体索引列表
    reward_refine = []             # 重标定后的全部奖励（下发给子进程）
    Nan_Net = []                   # 已失效个体
    global_best_one = -1

    times_recorder = {}
    for index in range(args.pop_size):
        times_recorder[index] = 0
    total_inter_num= 0

    # 注意：这里只给了 pop_size 个臂 —— RL 个体（index=pop_size）不参与 TS 选择，每轮固定采样一次
    TS = ThompsonSampling(len(pop), args.windows_length)    # 已删除 .c

    reset_ucb_time_steps = 0
    # 奖励尺度对齐参数（全局）：
    # 对齐公式：r' = (r - mu_new[i]) * scale[i] + mu_elite
    Final_reward_scale = []     # Final_reward_scale[i]  —— 第 i 个奖励函数的缩放系数
    Final_reward_mu_new = []    # Final_reward_mu_new[i] —— 第 i 个奖励函数新算出的均值（对齐时要减掉）
    for _ in range(args.pop_size):
        Final_reward_scale.append(1.0)
        Final_reward_mu_new.append(0.0)
    Final_reward_mu_elite = 0.0 # 精英奖励的均值（对齐的目标位置）

    RL_inter_num = 0
    EA_inter_num = 0

    # ============================================================
    # 主训练循环：按 “环境步数” 推进，直到总预算用尽
    # ============================================================
    while global_timesteps < args.total_timesteps:
        # ------------------------------------------------------------
        # 1 LLM 进化阶段： 每 LLM_freq 步执行一次
        # ------------------------------------------------------------
        if global_timesteps - previous_LLM >= use_LLM_for_Reward_search_freq:
            # 重置调度统计（进化后个体"身份"变了，旧的胜率不再可比）
            times_recorder = {}
            for index in range(args.pop_size):
                times_recorder[index] = 0
            TS = ThompsonSampling(len(pop), args.windows_length)    # 已删除 .c
            reset_ucb_time_steps = global_timesteps
            total_inter_num = 0
            t1 = time.time()
            # 把回放池里所有 org_info 导出成 data.pkl，
            # 用于下一轮 LLM 生成后的"沙箱验证"（拿到真实数值试跑新奖励函数）
            all_data_temp = []
            for d  in All_buffer.storge:
                all_data_temp.append(d[0])
            with open('./logs/' + name + '/data.pkl', 'wb') as f:
                pickle.dump(all_data_temp, f)
            print("Save all data", time.time()-t1)
            # 评估全种群：这一步决定"谁当精英"
            all_individual_success_rates = []
            all_individual_rewards = []
            all_individual_infos = []
            all_individual_own_rewards = []
            ea_num = len(pop)
            for index, ea_agent in enumerate(pop):

                if index in Nan_Net:
                    # 失效个体：给极差分数，确保不会被选为精英
                    all_individual_own_rewards.append(-1000000)
                    mean_rewards, mean_success, all_infos = -1000000, 0.0, ["Nan or Inf"]
                else:
                    if index == ea_num:
                        mean_rewards, mean_success, all_infos, _ = sac_trainer._evaluate_agent(ea_agent.actor_net)
                        all_individual_own_rewards.append(mean_rewards)
                    else:
                        mean_rewards, mean_success, all_infos, mean_own_reward = sac_trainer._evaluate_agent(ea_agent.actor_net, reward_function_pop[index], reward_input_name_pop[index])
                        all_individual_own_rewards.append(mean_own_reward)
                all_individual_success_rates.append(mean_success)
                all_individual_rewards.append(mean_rewards)
                all_individual_infos.append(all_infos)

            print("all_individual_success_rates", all_individual_success_rates)
            print("all_individual_rewards", all_individual_rewards)
            print("all_individual_own_rewards", all_individual_own_rewards)

            # ============================================================
            # 【改进 3】精英选择与置信度一致性
            # 原版在"成功率全 0"时用 all_individual_rewards 排序，这是环境侧信号
            # （_evaluate_agent 返回的真实 episode 回报），与论文一致。
            # 但 all_individual_own_rewards 是 LLM 奖励函数的自评，可被"刷分"，
            # 一旦误用会选出会拿高分但完不成任务的个体（实测出现过 6.9e61 的自评值）。
            # 此处在实现层面显式约束：只用环境侧信号（成功率为主、环境回报为辅）。
            # ============================================================
            succ_arr = np.asarray(all_individual_success_rates, dtype=np.float64)
            rew_arr = np.asarray(all_individual_rewards, dtype=np.float64)
            succ_arr = np.where(np.isfinite(succ_arr), succ_arr, -1.0)
            rew_arr = np.where(np.isfinite(rew_arr), rew_arr, -np.inf)

            if np.mean(succ_arr) == 0:
                best_code_index = int(np.argmax(rew_arr))
                elite_index_list = np.argsort(rew_arr)[-args.elite_num:][::-1]
                rrrrank = np.argsort(rew_arr)[::-1]
            else:
                # 成功率为主键、环境回报为次键的两级降序排序。
                # lexsort 以最后一个键为主键、各键均按升序排，故两个键都取负，
                # 等价于"成功率降序优先；成功率相同时 reward 高者优先"
                order = np.lexsort((-rew_arr, -succ_arr))
                best_code_index = int(order[0])
                elite_index_list = order[:args.elite_num]
                rrrrank = order
            
            
            global_best_one = best_code_index
            our_wandb.log(
                {'RL_inter_num': RL_inter_num, 'EA_inter_num': EA_inter_num, 'Best_code_index':best_code_index,'Best_policy_win_rate': np.max(all_individual_success_rates), 'Best_policy_reward': np.max(all_individual_rewards),
                 'Best_EA_policy_win_rate': np.max(all_individual_success_rates[:ea_num]),
                 'Best_EA_policy_reward': np.max(all_individual_rewards[:ea_num]), 'LLM_generate_num': LLM_generate_num, 'time_steps': global_timesteps})
            LLM_generate_num +=1
            best_info = all_individual_infos[best_code_index]
            previous_LLM = global_timesteps

            file_content = "Current time steps " + str(global_timesteps) + "\n"
            file_content += "Best index " + str(best_code_index) + "  \n"
            file_content += "Rank order" + str(rrrrank) + "\n"

            for iiii, string_r in enumerate(reward_string_pop):
                file_content += "============================"
                file_content += str(iiii)+"_" + str(string_r) + "\n"
                file_content += str(responses_list[iiii]) + "\n"

            with open("./logs/"+name + "_" + str(global_timesteps) +".txt", "w", encoding="utf-8") as file:
                file.write(file_content)

            our_wandb.save("./logs/"+name + "_" + str(global_timesteps) +".txt")

            current_code_feedback = code_feedback.format(
                win_rate=str(all_individual_success_rates[best_code_index]),
                # 注意 current_score 取的是 all_individual_rewards[-1]（列表最后一项），
                # 而不是 best_code_index 那一项 —— 这是原仓库写法，保留不动以免改变行为。
                current_score=str(all_individual_rewards[-1]),
                current_our_score=str(all_individual_own_rewards[best_code_index]), current_output=str(best_info))

            # 根据精英获取新的奖励函数
            # ★ 进化核心：把【精英个体的 LLM 原始回复】与【训练反馈】一并交给 LLM，生成 len(pop)+1-elite_num 个新奖励函数（正好填满所有非精英位置）。
            temp_reward_function_pop, temp_reward_input_name_pop, temp_reward_string_pop, temp_responses_list = get_reward_functions("./logs/" + name, LLM_generate_num, args, temp_org_info,None, 
                                                                                                                                     initial_system, initial_user, task_description, 
                                                                                                                                     input_dict_string, code_output_tip, False, 
                                                                                                                                     responses_list[best_code_index], 
                                                                                                                                     "We train the RL policy for " + str(args.LLM_freq) + " environment steps. \n"+current_code_feedback, 
                                                                                                                                     real_num= len(pop)+1 - args.elite_num)

            # ★ 淘汰 + 替换：精英保留，其余位置由新生成的奖励函数顶替
            agent_index_list = list(range(len(pop)))
            no_elite_list = list(set(agent_index_list) - set(elite_index_list))

            for iii, index in enumerate(no_elite_list):
                reward_function_pop[index] = temp_reward_function_pop[iii]
                reward_input_name_pop[index] = temp_reward_input_name_pop[iii]
                reward_string_pop[index] = temp_reward_string_pop[iii]
                responses_list[index] = temp_responses_list[iii]

            # 进化后"重新来过"：之前失效的个体此刻换上了新奖励，有机会复活
            Nan_Net = []
            reward_list_dict = {}
            new_reward_list_dict = {}
            # 原代码
            # for _ in range(args.pop_size):
            #     reward_list_dict[_] = []
            #     new_reward_list_dict[_] = []
            # 12.1.14.22 尝试 1：修复 KeyError: 2 错误
            # pop_size 个 EA 个体 + 1 个 RL 个体都要建 key，否则 RL 那列 KeyError
            # for _ in range(args.pop_size + 1):
            #     reward_list_dict[_] = []
            #     new_reward_list_dict[_] = []
            # 12.1.14.35 尝试 2
            # key 数量必须等于回放池里 reward_list 的实际长度
            # （= 个体数，随 pop_size 与进化轮次变化），不能硬编码 pop_size+1，否则 KeyError
            _n_reward_cols = len(All_buffer.storge[0][3]) if len(All_buffer.storge) > 0 else (args.pop_size + 1)
            print(f"[DEBUG] reward_list length = {_n_reward_cols}, pop_size = {args.pop_size}, "
                  f"len(reward_function_pop) = {len(reward_function_pop)}")
            for _ in range(_n_reward_cols):
                reward_list_dict[_] = []
                new_reward_list_dict[_] = []

            # ------ 重标注：用新奖励函数对 “全部历史数据” 重新计算奖励 ------
            for data_index, single_data in enumerate(All_buffer.storge):
                org_info, obs, action, reward_list, obs_, done = single_data
                # 收集旧奖励（统计旧分布），跳过 NaN/Inf
                # 原版
                # for _, rrr in enumerate(reward_list):
                #     if math.isnan(rrr) or math.isinf(rrr):
                #         continue
                #     reward_list_dict[_].append(rrr)
                # 尝试 3：
                for _col, rrr in enumerate(reward_list):
                    # reward_list 长度可能比 reward_function_pop 多 1（多出 RL 个体那列），
                    # 这列没有对应的奖励函数，跳过以免 KeyError
                    if _col not in reward_list_dict:
                        continue
                    if math.isnan(rrr) or math.isinf(rrr):
                        continue
                    reward_list_dict[_col].append(rrr)

                for index_index, rf in enumerate(reward_function_pop):
                    if index_index in elite_index_list:
                        # 精英的奖励函数没变，直接复用旧值
                        
                        new_reward_list_dict[index_index].append(reward_list[index_index])
                    else:
                        # 非精英换了新奖励函数，用 org_info 重新计算
                        input = []
                        for input_name in reward_input_name_pop[index_index]:
                            input.append(org_info[input_name])
                        _raw = rf(*input)[0]
                        if not np.isfinite(float(_raw)):
                            _raw = 0.0
                        # 原始量纲下放宽 10 倍，标准化后再由 safe_reward 收紧到 ±REWARD_CLIP
                        new_reward_list_dict[index_index].append(
                            float(np.clip(_raw, -REWARD_CLIP * 10, REWARD_CLIP * 10)))

            # ---- 计算每个新奖励函数对应的"尺度对齐系数" ----
            # 对齐原则：以精英奖励的标准差为目标尺度
            #   scale[i]  = sigma_elite / sigma_new[i]
            #   mu_new[i] = mean(new_reward[i])
            # 这样 (r - mu_new)*scale + mu_elite 之后，新奖励与精英奖励同量级、同基线。
            Elite_reward_scale = []
            
            # 【改进 1】精英侧统计量同样改用稳健估计，避免精英自身历史输出含离群值
            if len(reward_list_dict[int(best_code_index)]) > 0:
                Final_reward_mu_elite, best_reward_std = robust_stats(reward_list_dict[int(best_code_index)])
            else:
                Final_reward_mu_elite, best_reward_std = 0.0, 1.0

            
            our_wandb.log({'Scale/Individual_elite_std': best_reward_std, 
                           'Scale/Individual_elite_mean': Final_reward_mu_elite, 
                           'time_steps': global_timesteps})
            for ___ in range(len(pop)):
                if len(reward_list_dict[___]) == 0:
                    continue
                # 旧奖励的统计量
                std_dev = np.std(reward_list_dict[___])
                curr_max =  np.max(reward_list_dict[___])
                curr_min = np.min(reward_list_dict[___])
                curr_mean = np.mean(reward_list_dict[___])

                # 新奖励的统计量
                # 【改进 1】用分位裁剪 + MAD 代替 mean/std，抑制极端值污染
                _new_arr = np.asarray(new_reward_list_dict[___], dtype=np.float64).ravel()
                _new_arr = _new_arr[np.isfinite(_new_arr)]
                if _new_arr.size == 0:
                    new_std_dev, new_curr_mean = 1.0, 0.0
                    new_curr_max, new_curr_min = 0.0, 0.0
                else:
                    new_std_dev, new_curr_mean = robust_stats(_new_arr)
                    new_curr_max = float(np.max(_new_arr))
                    new_curr_min = float(np.min(_new_arr))
                

                # 记录新奖励均值，供运行时对齐使用
                Final_reward_mu_new[___] = new_curr_mean

                # 缩放系数：把新奖励的"分散程度"拉到与精英一致
                
                # 【改进 1】new_std_dev 已保证 > 0；再对 scale 本身做范围保护，
                # 防止某个个体尺度极小时把其他个体的奖励放大到溢出量级
                _scale = best_reward_std / new_std_dev if new_std_dev > 0 else 1.0
                if not np.isfinite(_scale):
                    _scale = 1.0
                _scale = float(np.clip(_scale, 1e-6, 1e6))
                Elite_reward_scale.append(_scale)
                

                our_wandb.log({'Scale/Individual_'+ str(___) + "_Reward_std": std_dev, 'Scale/Individual_'+ str(___) + "_Reward_mean": curr_mean,'Scale/Individual_'+ str(___) + "_Reward_max": curr_max, 'Scale/Individual_'+ str(___) + "_Reward_min": curr_min,'time_steps': global_timesteps})
                # our_wandb.log({'Scale/scale_elite_'+ str(___) + "_std": best_reward_std/new_std_dev, 'Scale/scale_pre_and_new' + str(___) + "_std": std_dev/new_std_dev,'Scale/Individual_' + str(___) + "_New_Reward_std": new_std_dev,
                #                'Scale/Individual_' + str(___) + "_New_Reward_mean": new_curr_mean,
                #                'Scale/Individual_' + str(___) + "_New_Reward_max": new_curr_max,
                #                'Scale/Individual_' + str(___) + "_New_Reward_min": new_curr_min, 'time_steps': global_timesteps})
                # 日志侧除法双保险：即使 new_std_dev 意外为 0 也不中断训练
                _safe_den = new_std_dev if (new_std_dev and np.isfinite(new_std_dev) and new_std_dev > 0) else 1e-6
                our_wandb.log({'Scale/scale_elite_'+ str(___) + "_std": best_reward_std/_safe_den, 'Scale/scale_pre_and_new' + str(___) + "_std": std_dev/_safe_den,'Scale/Individual_' + str(___) + "_New_Reward_std": new_std_dev,
                               'Scale/Individual_' + str(___) + "_New_Reward_mean": new_curr_mean,
                               'Scale/Individual_' + str(___) + "_New_Reward_max": new_curr_max,
                               'Scale/Individual_' + str(___) + "_New_Reward_min": new_curr_min, 'time_steps': global_timesteps})




            # data refresh
            print("Refresh all data start.....")
            Final_reward_scale = Elite_reward_scale

            # 精英的奖励函数没有发生改变，因此不做缩放/平移（scale=1, mu_new=mu_elite）
            for iiii in elite_index_list:
                Final_reward_mu_new[iiii] = Final_reward_mu_elite
                Final_reward_scale[iiii] =  1.0
            # ------ 真正改写共享回放池里每条样本的 reward_list ------
            for data_index, single_data in enumerate(All_buffer.storge):
                org_info, obs, action, reward_list, obs_, done = single_data
                other_rewards = []

                if args.buffer_transfer == 1:
                    # 简化模式：所有个体统一用"最佳个体"的奖励，不重算、不对齐
                    for index_index, rf in enumerate(reward_function_pop):
                        other_rewards.append(reward_list[best_code_index])
                    other_rewards.append(reward_list[best_code_index])
                elif args.buffer_transfer == 0:
                    # ★ 标准 LaRes 模式：逐个个体重新打标签 + 尺度对齐
                    for index_index, rf in enumerate(reward_function_pop):
                        if index_index in Nan_Net:
                            continue
                        if index_index in elite_index_list:
                            # 精英：沿用原有奖励值
                            other_rewards.append(reward_list[index_index])
                        else:
                            # 非精英：用新奖励函数重算，并按上面算好的系数对齐
                            input = []
                            for input_name in reward_input_name_pop[index_index]:
                                input.append(org_info[input_name])
                            try:
                                other_rewards.append(safe_reward(rf(*input)[0], Final_reward_mu_new[index_index], Final_reward_scale[index_index], Final_reward_mu_elite))
                            except Exception as e:
                                # 重标定阶段报错是致命的（会让数据与个体错位），直接终止并打印现场
                                print("!!!! 重大错误 !!! 数据重标注错误", e)
                                print(index_index, Final_reward_scale)
                                print(Nan_Net)
                                exit()
                                Nan_Net.append(index_index)
                                other_rewards.append(0.0)

                # 累积给子进程下发的重标定奖励（每条样本一个奖励向量）
                reward_refine.append(other_rewards)
                All_buffer.storge[data_index] = copy.deepcopy((org_info, obs, action, other_rewards, obs_, done))

            print("Data Refresh done .....")
            print("Refresh all agent start.....")

            # ------ 保存精英个体的全套模型与优化器状态 ------
            # 子进程里非精英会 load 这些文件做"热启动"并作为参数约束的锚点
            torch.save(all_individual[best_code_index].actor_net.state_dict(), model_path  + "/best_actor_net.pth")
            torch.save(all_individual[best_code_index].qf1.state_dict(), model_path + "/best_qf1.pth")
            torch.save(all_individual[best_code_index].qf2.state_dict(), model_path + "/best_qf2.pth")
            torch.save(all_individual[best_code_index].target_qf1.state_dict(), model_path + "/best_target_qf1.pth")
            torch.save(all_individual[best_code_index].target_qf2.state_dict(), model_path + "/best_target_qf2.pth")
            torch.save(all_individual[best_code_index].actor_optim.state_dict(), model_path + "/best_actor_optim.pth")
            torch.save(all_individual[best_code_index].qf1_optim.state_dict(), model_path + "/best_qf1_optim.pth")
            torch.save(all_individual[best_code_index].qf2_optim.state_dict(), model_path + "/best_qf2_optim.pth")
            best_log_alpha = copy.deepcopy(all_individual[best_code_index].log_alpha.detach().clone().data)

            print("get current best_log_alpha", best_log_alpha)
            global_best_index_num = elite_index_list
            print("Refresh all agent done.....")
            # 置 1：下一轮下发时通知子进程"刚发生过进化，需要装载精英模型"
            update_model_flag = 1
            RL_inter_num = 0
            EA_inter_num = 0

        # 内层循环复位：每隔 inter_loop_freq 步清空一次调度统计，
        # 相当于周期性"重新探索"，避免某个个体长期霸占采样机会。
        if global_timesteps - reset_ucb_time_steps > args.inter_loop_freq:
            reset_ucb_time_steps = global_timesteps
            
            times_recorder = {}
            for index in range(args.pop_size ):
                times_recorder[index] = 0
          # ucb_ma = UCBManager(len(pop), args.ucb_type)
            total_inter_num = 0

        total_ep_reward = 0
        all_data_list = []
        fitness = {}

        inter_list = []
        temp_best = []

        # ------------------------------------------------------------
        # 2 采样阶段：用汤普森采样选出最多 len(pop) 个不同的 EA 个体各跑 1 个 episode
        # ------------------------------------------------------------
        for indexaaa in range(len(pop)):
            worker_idx = TS.select_arm(Nan_Net)
            if worker_idx in Nan_Net:
                # 理论上不会发生：失效个体已在 select_arm 里被屏蔽
                print("Another big error?????", worker_idx, Nan_Net)
                exit()
            if worker_idx == len(pop):
                # 选到了 RL 个体（不在 TS 臂里，理论上不会走到），跳过
                inter_list.append(len(pop))
                continue
            if worker_idx in inter_list:
                # 本轮已经采过这个个体，跳过 => 一轮内尽量不重复，保证多样化的数据
                continue
            inter_list.append(worker_idx)
            ea_agent = pop[worker_idx]
            EA_inter_num +=1
            times_recorder[worker_idx] = times_recorder[worker_idx]  + 1
            total_inter_num +=1
            # 用该个体自己的策略采样，数据写入共享池（带全部奖励函数的奖励向量）
            ep_reward, ep_steps, data_list, success = evluate(worker_idx, env, Nan_Net, ea_agent.actor_net, args, All_buffer, reward_function_pop, reward_input_name_pop, responses_list, "./logs/" + name , LLM_generate_num, reward_string_pop, name, Final_reward_scale, Final_reward_mu_elite,Final_reward_mu_new)
            if ep_reward is None:
                # 采样失败（NaN 或自身奖励报错）=> 标记失效，本回合数据丢弃
                Nan_Net.append(worker_idx)
                continue
            all_data_list +=data_list
            total_ep_reward += ep_steps
            fitness[worker_idx] = ep_reward

            # ★ 用"任务真实成功与否"更新 Thompson Sampling 的后验
            TS.update(worker_idx, float(success))
            temp_best.append(ep_reward)
            print(worker_idx, " worker ",ep_reward)

        # RL 个体每轮固定采样一次（不参与 TS 选择），持续提供"原始奖励"视角的数据
        rl_ep_reward, ep_steps, data_list, success = evluate(len(pop), env,Nan_Net, sac_trainer.actor_net, args, All_buffer, reward_function_pop, reward_input_name_pop, responses_list, "./logs/" + name , LLM_generate_num, reward_string_pop, name, Final_reward_scale, Final_reward_mu_elite,Final_reward_mu_new)
        # temp_best.append(ep_reward)
        RL_inter_num +=1
        all_data_list += data_list
        total_ep_reward += ep_steps
        fitness[len(pop)] = rl_ep_reward
        print(global_timesteps, " RL reward", rl_ep_reward)

        if len(temp_best) > 0:
            print(global_timesteps, " EA best ", np.max(temp_best))

        all_scores = TS.get_scores()
        print("fitness", fitness)
        for _, score in enumerate(all_scores):
            print(_, " index ", score)

        # 推进全局步数预算
        global_timesteps += total_ep_reward

        t1 = time.time()    # save data

        # ------------------------------------------------------------
        # 3 下发阶段：
        #   将本轮新数据 + 训练量 + 是否进化等指令发给每个子进程
        #   * 若个体失效则发送 0，让其空转保持运行防止主进程卡死
        # ------------------------------------------------------------
        for agent_index,  _ in enumerate(worker_pop):
            #print(agent_index, "send best log alpha", best_log_alpha)
            if agent_index not in Nan_Net:
                parameters[agent_index] = (len(All_buffer.storge), total_ep_reward,all_data_list, All_buffer.next_idx, update_model_flag, best_log_alpha, global_best_index_num, reward_refine, global_best_one)
            else:
                parameters[agent_index] = (len(All_buffer.storge), 0, all_data_list, All_buffer.next_idx, update_model_flag,best_log_alpha, global_best_index_num, reward_refine, global_best_one)

        # 一指令只用一次：清空，避免下一轮重复触发进化
        best_log_alpha = None
        reward_refine = []

        if global_timesteps - previous_print > args.display_interval:
            # 开始进行评估
            best_EA_rewards = []
            best_EA_win_rates = []
            for index, ea_agent in enumerate(pop):
                # 评估时 “不传奖励函数” => 统计的是环境原始奖励与真实成功率，
                # 这样不同奖励函数的个体之间才可比。
                mean_rewards, mean_success, _ , _= sac_trainer._evaluate_agent(ea_agent.actor_net)
                if mean_rewards is None:
                    if index not in Nan_Net:
                        Nan_Net.append(index)
                    mean_rewards = -100000
                    mean_success = 0.0
                best_EA_rewards.append(mean_rewards)
                best_EA_win_rates.append(mean_success)

                agent_string = "EA_" + str(index) +"_"
                our_wandb.log({ agent_string+'Rewards': mean_rewards, agent_string+'Success': mean_success,'time_steps': global_timesteps})

            # 记录"种群最优"（论文曲线通常上报这个）
            EA_best_rewards = np.max(best_EA_rewards)
            EA_best_success = np.max(best_EA_win_rates)
            our_wandb.log({'Nan_num':len(Nan_Net), 'EA_Rewards': EA_best_rewards, 'EA_Success': EA_best_success, 'time_steps': global_timesteps})
            print('[{}] Frames: {}, EA Rewards: {:.3f}, Success: {:.3f}'.format(datetime.now(), global_timesteps, EA_best_rewards, EA_best_success))

        # 收集完样本后，开始更新网络
        t1 = time.time()

        # ------------------------------------------------------------
        # 3` 回传阶段：从队列收取每个子进程训练后的网络参数，写回主进程的 “真身” 个体
        # ------------------------------------------------------------
        for _ in range(len(all_individual)- len(Nan_Net)):
            tt = time.time()
            agent_index, actor_state_dict, qf1_state_dict, qf2_state_dict, q1_target_state_dict, q2_target_state_dict, actor_opt_state_dict, q1_opt_state_dict, q2_opt_state_dict, qf1_loss, qf2_loss, actor_loss, alpha, alpha_loss , current_alpha, actor_fau, Q1_fau, Q2_fau , KL_loss, kl_q1_loss, kl_q2_loss, time_cost_list, total_train_time, train_sub_space_time = queue.get()

            t2 = time.time()

            all_individual[agent_index].actor_net.load_state_dict(actor_state_dict)
            all_individual[agent_index].qf1.load_state_dict(qf1_state_dict)
            all_individual[agent_index].qf2.load_state_dict(qf2_state_dict)
            all_individual[agent_index].target_qf1.load_state_dict(q1_target_state_dict)
            all_individual[agent_index].target_qf2.load_state_dict(q2_target_state_dict)
            all_individual[agent_index].actor_optim.load_state_dict(actor_opt_state_dict)
            all_individual[agent_index].qf1_optim.load_state_dict(q1_opt_state_dict)
            all_individual[agent_index].qf2_optim.load_state_dict(q2_opt_state_dict)
            all_individual[agent_index].log_alpha.data = current_alpha

            # ------------------------------------------------------------
            # 4 日志阶段：记录每个个体的学习奖励、损失、alpha、KL 约束、以及 “被选中比例”
            # ------------------------------------------------------------
            agent_string = "EA_" + str(agent_index)
            if agent_index in fitness.keys():
                our_wandb.log(
                    {agent_string + '/Learning_Reward': fitness[agent_index],
                     'time_steps': global_timesteps})
            our_wandb.log({agent_string + "_q1_KL": kl_q1_loss, 
                           agent_string + "_q2_KL": kl_q2_loss, 
                           agent_string + "_KL": KL_loss, 
                           agent_string +'_selected_ratio': times_recorder[agent_index]/total_inter_num, 
                           'total_inter_num':total_inter_num,agent_string + '/actor_fau': actor_fau, agent_string + '/Q1_fau': Q1_fau, 
                           agent_string + '/Q2_fau': Q2_fau, agent_string +'/Q_loss': qf1_loss, 
                           agent_string+'/Actor_loss': actor_loss, 
                           agent_string+'/Alpha_loss': alpha_loss, 
                           agent_string+'/Alpha': alpha, 
                           'time_steps': global_timesteps})
        print("Avg train time ", (time.time()-t1)/total_ep_reward)
        # 训练回传已处理完，清除进化标志，避免重复装载精英模型
        update_model_flag = 0

        if global_timesteps - previous_print > args.display_interval:
            previous_print = global_timesteps
            # ⚠️ RL 个体的评估在此被硬编码短路（原仓库做法）：
            #    from_scratch 版本里 sac_trainer 不接受梯度更新，
            #    所以它的指标没有意义，直接记固定值占位，避免浪费评估预算。
            mean_rewards = -1000
            mean_success = 0.0

            if mean_success > EA_best_success:
                ea_better = 0.0
            else:
                ea_better = 1.0

            our_wandb.log(
                {'EA_better_ratio': ea_better,
                 'Rewards': np.max([mean_rewards, EA_best_rewards]), 'Success': np.max([EA_best_success, mean_success]),
                 'RL_Rewards': mean_rewards, 'RL_Success': mean_success, 'T_Reward': Reward_recorder.mean,
                 'Q_loss': qf1_loss, 'Actor_loss': actor_loss, 'Alpha_loss': alpha_loss, 'Alpha': alpha,
                 'time_steps': global_timesteps})
            print(
                '[{}] Frames: {}, RL ewards: {:.3f}, Success: {:.3f}, T_Reward: {:.3f}, QF1: {:.3f}, QF2: {:.3f}, AL: {:.3f}, Alpha: {:.3f}, AlphaL: {:.3f}'.format(
                    datetime.now(), \
                    global_timesteps, mean_rewards, mean_success, Reward_recorder.mean, qf1_loss, qf2_loss,
                    actor_loss, alpha, alpha_loss))
            # torch.save(sac_trainer.actor_net.state_dict(),
            #            sac_trainer.model_path + '/model.pt' if args.random_init else sac_trainer.model_path + '/fixed_model.pt')
            # if mean_success == 1:
            #     torch.save(sac_trainer.actor_net.state_dict(),
            #                sac_trainer.model_path + '/best_model.pt' if args.random_init else sac_trainer.model_path + '/fixed_best_model.pt')
            torch.save(sac_trainer.actor_net.state_dict(), sac_trainer.model_path + '/fixed_model.pt')
            if mean_success == 1:
                torch.save(sac_trainer.actor_net.state_dict(), sac_trainer.model_path + '/fixed_best_model.pt')

     # ---- 训练结束：回收所有子进程 ----
    for _, worker in enumerate(worker_pop):
        worker.terminate()
        worker.join()
        del worker