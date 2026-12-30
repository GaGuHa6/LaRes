"""
任务配置与公共工具
"""
import copy

import numpy as np
import torch
from torch.distributions.normal import Normal
from torch.distributions import Distribution
from rlkit.envs.wrappers import NormalizedBoxEnv
import metaworld.envs.mujoco.env_dict as _env_dict
from gym.wrappers.time_limit import TimeLimit


#———————————— 1. 任务字典 ————————————

# criteria_code_dict：成功判定的参考代码片段
# 告诉 LLM 各个实验任务怎样才算完成，让 LLM 围绕这些量来设计奖励
criteria_code_dict = {}

# task_description_dict：一句话任务描述，直接填进 system prompt 的 {task_target}
task_description_dict = {}

# input_dict：告诉 LLM "环境里可以拿到哪些变量"
input_dict = {}

# parents_function_dict：人工编写的 `_gripper_caging_reward`（夹爪包夹/抓取奖励）
parents_function_dict = {}

# reward_function_dict：人工设计的初始奖励函数（"with init" 版本的起点）
reward_function_dict = {}

import sys
import multiprocessing as mp
# 必须用 'spawn' 而不是 fork：父进程里有 MuJoCo 环境句柄、CUDA 上下文、wandb 连接，
# fork 会让子进程继承这些不可安全共享的状态。spawn 会让子进程重新 import 本模块。
# 这也是为什么 Worker 里持有的一切都必须可 pickle（或显式传入）。
mp.set_start_method('spawn', force=True)
from sac import sac_agent


#———————————— 2. 多进程训练核心 ————————————

import random
import time
from replay_buffer import replay_buffer
import pickle

class Worker(mp.Process):
    """
    个体训练子进程：每个个体（EA 种群成员 / RL 个体）一个 Worker。

    主进程负责"与环境交互、评估、LLM 调用、全局调度"，
    子进程只负责"在自己的奖励列上做 SAC 梯度更新"——两者通过三条通道通信：

        主进程 --parameters[p_id]--> 子进程
            (缓冲池大小, 要训练的步数, 新增的转移数据, next_idx,
             是否装载精英模型, 精英 log_alpha, 精英索引, 重标定后的奖励, 全局最优索引)

        子进程 --queue.put(...)--> 主进程
            (p_id, 各网络 state_dict, 各损失, alpha, FAU, KL, 耗时)

    这样拆分的意义在于：环境交互（受 MuJoCo 单线程限制）和梯度更新（可并行）
    能在不同进程里同时进行，而共享回放池只在主进程里有一份"真身"，
    子进程各自维护一份**副本**，通过接收新增数据来保持一致。
    """

    def __init__(self, replaybuffer, p_id , buffer_size, memory_path , model_path, target_update_interval, seed, parameters, queue, model, env_name, env, eval_env, args):
        """
        构建子进程对象（注意：此时尚未真正启动）

        Args:
            replaybuffer: 主进程的共享回放池，会被 deepcopy 到子进程作为本地副本。
            p_id: 本个体在种群中的编号；同时决定它在 reward_list 里读哪一列奖励。
            buffer_size: 回放池容量。
            memory_path: 经验数据保存路径（当前未使用）。
            model_path: 精英模型 .pth 的保存/加载目录。
            target_update_interval: 每多少次更新做一次目标网络软更新。
            seed: 随机种子。
            parameters: mp.Manager().dict()，主进程写入指令。
            queue: mp.Manager().Queue()，子进程回传训练结果。
            model: LLM 模型名（透传给 sac_agent，实际不参与计算）。
            env_name: 环境名。
            env: 训练环境。
            eval_env: 评估环境。
            args: 全局超参数。
        """
        super(Worker, self).__init__()
        self.p_id = p_id
        self.memory_path = memory_path
        self.parameters = parameters
        self.model_path = model_path
        self.target_update_interval = target_update_interval
        self.queue = queue
        self.model = model
        self.env = env
        self.env_name = env_name
        self.eval_env = eval_env
        self.args =args
        # 每个子进程都有独立的 sac_agent（独立的一套网络与优化器）
        self.sac_trainer = sac_agent(self.model, self.env_name, self.env, self.eval_env, self.args, None)
        self.seed = seed
        # 本地回放池副本：与主进程保持"同步但不共享"，靠消息传增量
        self.All_buffer = copy.deepcopy(replaybuffer)

        t1 = time.time()
        print("load net time cost ", time.time()-t1)
        # 历史遗留：动态奖励混合相关字段
        self.start_to_elite = False
        self.target_index = None
        self.dynamic_weight = 1.0
        self.current_step = 0
        # elite_* 保存精英网络的一份"快照"，用作参数距离约束的锚点，
        # 防止换奖励后本个体把之前学到的东西彻底忘掉（灾难性遗忘）。
        temp_agent = sac_agent(self.model, self.env_name, self.env, self.eval_env, self.args, None)
        self.elite_actor = temp_agent.actor_net
        self.elite_q1 = temp_agent.qf1
        self.elite_q2 = temp_agent.qf2

        self.constraint_kl = False

    def run(self):
        """子进程主循环：等待主进程下发指令 → 更新本地状态 → 训练 → 回传结果。"""
        np.random.seed(self.seed)
        random.seed(self.seed)
        torch.manual_seed(self.seed)

        while True:
            # 原代码：
            # 忙等主进程为本 pid 写入指令（Manager.dict 没有条件变量，
            # 所以用极短 sleep 轮询；100 微秒是兼容性最好的折中）
            # while self.p_id not in self.parameters:
            #     time.sleep(0.5)
            # 尝试 5：
            # 原写法 sleep(0.0001) 是 100 微秒忙等：6 个 Worker 同时以 10kHz 轮询
            # Manager.dict，会让 Manager 无法完成 pickle 传输，报
            # "pickle data was truncated" 并导致 Manager 进程崩溃、Worker 永久死锁。
            # 改为 0.05 秒（20Hz）轮询，CPU 开销可忽略，且不会压垮 Manager。
            # while self.p_id not in self.parameters:
            #     time.sleep(0.05)
            _wait_start = time.time()
            while self.p_id not in self.parameters:
                time.sleep(0.05)
                # 防御：主进程若已退出或 Manager 崩溃，避免子进程永久挂起
                if time.time() - _wait_start > 1800:
                    print(f"[Worker-{self.p_id}] 等待主进程指令超时（30 分钟），退出")
                    return

            t1 = time.time()
            # 解包主进程下发的 9 元组：
            #   main_process_buffer_size —— 主进程回放池当前大小（用于一致性断言）
            #   train_num               —— 本轮要执行的梯度更新次数（≈ 本轮新增步数）
            #   added_data              —— 本轮新增的转移数据
            #   next_idx                —— 主进程回放池的写入指针，需同步
            #   update_model_flag       —— 1 表示刚发生 LLM 进化，需要装载精英模型
            #   log_alpha               —— 精英个体的 alpha（温度参数）
            #   best_index              —— 精英个体索引列表
            #   reward_list             —— 重标定后每个个体的奖励（按样本，见下）
            #   global_best_one         —— 全局最优个体索引
            main_process_buffer_size, train_num, added_data, next_idx, update_model_flag, log_alpha , best_index, reward_list, global_best_one  = self.parameters[self.p_id]
            # 读完即删，下一次轮询会等到主进程再次写入
            del self.parameters[self.p_id]
            t2 = time.time()

            if update_model_flag and self.p_id not in best_index:
                # ---- 本个体不是精英，且刚好发生了 LLM 进化 ----
                # 它被分配了一个新奖励函数，于是把"最佳个体的策略"作为热启动起点，
                # 这样新奖励不必从零学起，避免每次进化都白手起家。
                print("Update ", self.p_id, " To Best ",best_index)
                print(self.p_id, "worker before", self.sac_trainer.log_alpha)
                print("worker get log_alpha", log_alpha, " best index", best_index)
                self.sac_trainer.actor_net.load_state_dict(torch.load(self.model_path + "/best_actor_net.pth"))
                # ⚠️ 这里的 `self.p_id != 5` 是硬编码遗留：按原实现只有编号 5 的子进程
                #    不做完整的约束初始化（猜测与原实验里 RL 个体/特定槽位有关）。
                #    种群规模 != 6 时该条件可能永远成立，从而所有个体都开启约束。
                # if self.p_id != 5:    # 原本代码
                if self.p_id not in best_index: # 修改后
                    # 开启"参数距离约束"：在更新时额外惩罚与精英网络的偏离
                    self.constraint_kl = True
                    self.start_to_elite = True
                    self.elite_actor.load_state_dict(torch.load(self.model_path + "/best_actor_net.pth"))
                    self.elite_q1.load_state_dict(torch.load(self.model_path + "/best_qf1.pth"))
                    self.elite_q2.load_state_dict(torch.load(self.model_path + "/best_qf2.pth"))

                    self.sac_trainer.qf1.load_state_dict(torch.load(self.model_path + "/best_qf1.pth"))
                    self.sac_trainer.qf2.load_state_dict(torch.load(self.model_path + "/best_qf2.pth"))
                    self.sac_trainer.target_qf1.load_state_dict(torch.load(self.model_path + "/best_target_qf1.pth"))
                    self.sac_trainer.target_qf2.load_state_dict(torch.load(self.model_path + "/best_target_qf2.pth"))
                    self.sac_trainer.log_alpha.data = copy.deepcopy(log_alpha)

                    # 优化器状态（Adam 的动量）也一并继承，热启动更平滑
                    self.sac_trainer.actor_optim.load_state_dict(torch.load(self.model_path + "/best_actor_optim.pth"))
                    self.sac_trainer.qf1_optim.load_state_dict(torch.load(self.model_path + "/best_qf1_optim.pth"))
                    self.sac_trainer.qf2_optim.load_state_dict(torch.load(self.model_path + "/best_qf2_optim.pth"))
                print("Done ....")

            if update_model_flag:
                # 精英个体保持自身模型与原奖励，不做任何约束
                if self.p_id in best_index:
                    self.constraint_kl = False
                    self.start_to_elite = False
            t3 = time.time()

            if update_model_flag and self.p_id not in best_index:
                # ---- 历史数据重标定（Relabeling）----
                # reward_list 是一个列表，下标对应回放池中的样本序号，
                # 其值是该样本在**新奖励函数**下重新计算出的奖励向量。
                # 于是把本地回放池里旧的奖励向量整列替换掉：
                #   注意 org_info 被替换为 []（子进程训练时用不到），以节省内存/传输。
                # 这是 LaRes 复用历史样本的关键一步：无需重新与环境交互。
                assert  len(self.All_buffer.storge) == len(reward_list)
                sys.stdout.write(f"assert equal????? {len(self.All_buffer.storge)} == {len(reward_list)}\n")
                print("Relabel all data .....", len(self.All_buffer.storge), " ", len(reward_list))
                for index_index, data in enumerate(self.All_buffer.storge):
                    org_data, obs, action, _, obs_, done = data
                    self.All_buffer.storge[index_index]= ([], obs, action, reward_list[index_index], obs_, done )
                print("Relabel Done .....")
            t4 = time.time()


            # ---- 追加本轮新采集的样本 ----
            for data in added_data:
                self.All_buffer.add(*data)

            # 原版
            # 一致性检查：同步之后本地副本必须和主进程一样大
            assert  main_process_buffer_size == len(self.All_buffer.storge)
            # 尝试 4
            if main_process_buffer_size != len(self.All_buffer.storge):
                print(f"[SYNC-MISMATCH] p_id={self.p_id} "
                      f"main_size={main_process_buffer_size} "
                      f"local_size={len(self.All_buffer.storge)} "
                      f"added={len(added_data)} "
                      f"update_model_flag={update_model_flag} "
                      f"next_idx={next_idx}")
                # 自动纠正：以主进程为准，避免子进程直接崩掉
                self.All_buffer.next_idx = next_idx
          
            # 同步回放池的环形写指针，保证后续 add() 与主进程一致地覆盖旧样本
            self.All_buffer.next_idx = next_idx
            # 以下三个列表是网络健康度诊断指标（激活单元比例 FAU）
            mean_actor_fau = []
            mean_q1_fau = []
            mean_q2_fau = []

            t5 = time.time()
            # load memory
            # train_num 由主进程设为"本轮新采集的环境步数"，即 update-to-data ≈ 1
            if train_num > 0 :
                train_time_cost_list =[]
                for _ in range(train_num):
                    temp_weight = 1.0
                    # 核心调用：只用本个体那一列奖励（self.p_id）训练。
                    # constraint_kl=True 时（非精英个体）额外加上与精英网络的参数距离约束。
                    qf1_loss, qf2_loss, actor_loss, alpha, alpha_loss, actor_fau, q1_fau, q2_fau, kl_loss, q1_kl_loss, q2_kl_loss , one_train_time_cost_list= self.sac_trainer._update_newtork(self.All_buffer, self.p_id, self.target_index, self.dynamic_weight,False, self.constraint_kl, temp_weight, self.elite_actor, self.elite_q1, self.elite_q2)

                    train_time_cost_list.append(one_train_time_cost_list)
                    mean_actor_fau.append(actor_fau)
                    mean_q1_fau.append(q1_fau)
                    mean_q2_fau.append(q2_fau)
                    # update the target network
                    if _ % self.target_update_interval == 0:
                        self.sac_trainer._update_target_network(self.sac_trainer.target_qf1, self.sac_trainer.qf1)
                        self.sac_trainer._update_target_network(self.sac_trainer.target_qf2, self.sac_trainer.qf2)
                total_train_time = np.sum(train_time_cost_list)
                # 各阶段平均耗时（剖析训练瓶颈用）
                train_sub_space_time = np.mean(train_time_cost_list, axis=0)/train_num

                t6 = time.time()

                time_cost_list = [t6-t5, t5-t4, t4-t3, t3-t2, t2-t1]
                # 把训练后的完整网络状态回传主进程：主进程据此刷新"真身"个体，
                # 下一轮就能用它去和环境交互、做评估（即"参数回传"机制）。
                self.queue.put((self.p_id, self.sac_trainer.actor_net.state_dict(), self.sac_trainer.qf1.state_dict(), self.sac_trainer.qf2.state_dict(),  self.sac_trainer.target_qf1.state_dict(), self.sac_trainer.target_qf2.state_dict(),  self.sac_trainer.actor_optim.state_dict(),  self.sac_trainer.qf1_optim.state_dict(),  self.sac_trainer.qf2_optim.state_dict(), qf1_loss, qf2_loss, actor_loss, alpha, alpha_loss, self.sac_trainer.log_alpha.data,  np.mean(mean_actor_fau), np.mean(mean_q1_fau), np.mean(mean_q2_fau),kl_loss,  q1_kl_loss, q2_kl_loss, time_cost_list, total_train_time, train_sub_space_time))

def make_metaworld_env(cfg, seed):
    """
    按环境名构建 MetaWorld 环境，并套上标准包装

    包装链条：MetaWorld Env → NormalizedBoxEnv（动作归一化到 [-1,1]）
             → TimeLimit（按 max_path_length 截断）
    之后主脚本还会再套一层 `env_wrapper`（按 args.episode_length 截断并计步）。

    Args:
        cfg: 参数对象，需要 cfg.env_name 字段。
        seed: 环境随机种子。

    Returns:
        TimeLimit: 包装后的环境。
    """
    env_name = cfg.env_name
    # 优先在 v2 任务表里找，找不到再退回 v1
    if env_name in _env_dict.ALL_V2_ENVIRONMENTS:
        env_cls = _env_dict.ALL_V2_ENVIRONMENTS[env_name]
    else:
        env_cls = _env_dict.ALL_V1_ENVIRONMENTS[env_name]

    # 实例化环境（不传参 => 使用默认的 mocap 控制模式）
    env = env_cls()

    # _freeze_rand_vec=False：每次 reset 重新采样物体初始位置（增加多样性）
    env._freeze_rand_vec = False
    # 手动标记"任务已设置"，绕过 MetaWorld 内部 `_set_task_called` 的检查
    env._set_task_called = True
    env.seed(seed)

    # NormalizedBoxEnv 把动作空间改成 [-1,1]；TimeLimit 限制单回合长度
    return TimeLimit(NormalizedBoxEnv(env), env.max_path_length)

class env_wrapper:
    """
    轻量环境包装：在 MetaWorld/TimeLimit 之外再加一层"按 episode_length 截断"。

    为什么要多这一层：MetaWorld 的 max_path_length 随任务不同（如 200/500），
    而 LaRes 希望所有任务用统一的 episode_length（默认 150）来计步，
    这样不同任务之间的样本预算才可比。

    另外它提供 `._env` 属性，主脚本正是通过 `env._env.get_dict()`
    拿到奖励函数需要的全部原始变量。
    """

    def __init__(self, env, args):
        """包装环境并透传观测/动作空间。

        Args:
            env: 被包装的环境（通常是 TimeLimit(NormalizedBoxEnv(...))）。
            args: 需要 args.episode_length。
        """
        self._env = env
        self.args = args
        self.observation_space = self._env.observation_space
        self.action_space = self._env.action_space

    def reset(self):
        """重置环境与步数计数器。"""
        self.timesteps = 0
        obs = self._env.reset()
        return obs

    def step(self, action):
        """执行一步；到达 episode_length 时强制 done。

        Args:
            action: 已映射到环境真实范围的动。

        Returns:
            tuple: (obs, reward, done, info)。
        """
        # revise the correct action range
        obs, reward, done, info = self._env.step(action)
        # increase the timesteps
        self.timesteps += 1
        # 统一截断长度（注意：这里只是把 done 置 True，梯度上的 bootstrap 也一并关闭）
        if self.timesteps >= self.args.episode_length:
            done = True
        return obs, reward, done, info
    
    def render(self):
        """
        to be Implemented during execute the demo
        """
        self._env.render()

    def seed(self, seed):
        """
        set environment seeds
        """
        self._env.seed(seed)

