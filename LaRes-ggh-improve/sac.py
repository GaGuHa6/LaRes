"""
SAC 智能体
"""
import time
import numpy as np
import torch

import copy, os
from torch.distributions.normal import Normal
from torch.distributions import Distribution
from rlkit.envs.wrappers import NormalizedBoxEnv
from datetime import datetime

from models import flatten_mlp, tanh_gaussian_actor
from replay_buffer import replay_buffer

class tanh_normal(Distribution):
    """
    Tanh-Normal 分布，先在正态分布上采样，再用 tanh 压到（-1，1）

    SAC 的连续动作策略常用这种“压缩高斯”
    """
    def __init__(self, normal_mean, normal_std, epsilon=1e-6, cuda=False):
        """
        用均值与标准差构造底层正态分布。

        Args：
            normal_mean：高斯均值张量。
            normal_std：高斯标准差张量（注意是 std，不是 log_std）。
            epsilon：数值稳定项，避免 log(1 - a^2) 在 |a|→1 时发散。
            cuda：是否在 GPU 上构造辅助张量。
        """
        self.normal_mean = normal_mean
        self.normal_std = normal_std
        self.cuda = cuda
        self.normal = Normal(normal_mean, normal_std)
        self.epsilon = epsilon

    def log_prob(self, value, pre_tanh_value=None):
        """
        计算（未压缩高斯的）对数似然，并做 tanh 变换的雅可比修正。

        Args：
            value：已压缩的动作 a = tanh(z)。
            pre_tanh_value：若已知 z 则直接传入，避免反解 arctanh 的数值误差。

        Returns：
            torch.Tensor：每个动作维度的 log 概率密度。
        """
        if pre_tanh_value is None:
            # 反解 arctanh：arctanh(a) = 0.5 * log((1+a)/(1-a))
            pre_tanh_value = torch.log((1 + value) / (1 - value)) / 2
        # 正态密度 - 雅可比对数项 log(1 - a^2)
        return self.normal.log_prob(pre_tanh_value) - torch.log(1 - value * value + self.epsilon)

    def sample(self, return_pretanh_value=False):
        """
        采样（不可导）。用于与环境交互、收集数据。

        Args:
            return_pretanh_value: 是否额外返回 tanh 前的 z。

        Returns:
            动作（或 (动作, z) 元组）。
        """
        # detach：采样不应回传梯度，切断计算图
        z = self.normal.sample().detach()
        if return_pretanh_value:
            return torch.tanh(z), z
        else:
            return torch.tanh(z)

    def rsample(self, return_pretanh_value=False):
        """
        重参数化采样（可导）。用于 actor 损失的反向传播。

        采用 z = μ + σ·ε（ε ~ N(0,1)），使梯度能穿过采样操作传到 μ 与 σ。

        Args:
            return_pretanh_value: 是否额外返回 tanh 前的 z（后面算 log_prob 要用）。

        Returns:
            动作（或 (动作, z) 元组）。
        """
        # 构造与 μ/σ 同形状的标准正态张量
        sample_mean = torch.zeros(self.normal_mean.size(), dtype=torch.float32, device='cuda' if self.cuda else 'cpu')
        sample_std = torch.ones(self.normal_std.size(), dtype=torch.float32, device='cuda' if self.cuda else 'cpu')
        z = (self.normal_mean + self.normal_std * Normal(sample_mean, sample_std).sample())
        # 让 z 成为叶子可导张量，保证 actor 损失能反传到策略参数
        z.requires_grad_()
        if return_pretanh_value:
            return torch.tanh(z), z
        else:
            return torch.tanh(z)

class reward_recorder:
    """
    滑动窗口式的"每回合累计奖励"记录器。

    内部 buffer 每个元素代表一个 episode 的总奖励（[0.0] 起手表示当前 episode 正在累计），
    超过 history_length 就丢弃最旧的，于是 mean 给出的是最近若干个 episode 的平均回报。
    """
    def __init__(self, history_length=100):
        """
        初始化记录器

        Args:
            history_length: 保留多少个最近的 episode 数据。
        """
        self.history_length = history_length
        # the empty buffer to store rewards
        self.buffer = [0.0]
        self._episode_length = 1

    # add rewards
    def add_rewards(self, reward):
        """
        把一步奖励累加到当前 episode 的总奖励上
        """
        self.buffer[-1] += reward

    # start new episode
    def start_new_episode(self):
        """
        开启新 episode：必要时淘汰最旧记录，并追加一个 0.0 作为新的累计槽
        """
        if self.get_length >= self.history_length:
            self.buffer.pop(0)
        # append new one
        self.buffer.append(0.0)
        self._episode_length += 1

    # get length of buffer
    @property
    def get_length(self):
        """当前 buffer 中的记录条数。"""
        return len(self.buffer)

    @property
    def mean(self):
        """最近若干个 episode 的平均回报。"""
        return np.mean(self.buffer)

    # get the length of total episodes
    @property
    def num_episodes(self): # 似乎没有被调用过
        """历史累计执行过的 episode 总数。"""
        return self._episode_length

class get_action_info:
    """
    把 actor 网络输出的 (mean, std) 封装成可操作的动作分布
    """

    def __init__(self, pis, cuda=False):
        """
        构造动作分布

        Args:
            pis: actor 前向输出 (mean, std)。
            cuda: 是否使用 GPU。
        """
        self.mean, self.std = pis
        self.dist = tanh_normal(normal_mean=self.mean, normal_std=self.std, cuda=cuda)

    # select actions
    def select_actions(self, exploration=True, reparameterize=True):
        """
        选择动作

        Args:
            exploration: True 时从策略分布采样（训练/探索）；
                         False 时取 tanh(mean)（确定性动作，用于评估）。
            reparameterize: True 用可导的 rsample，并返回 tanh 前的值（算 log_prob 需要）；
                            False 用不可导的 sample（只与环境交互）。

        Returns:
            动作张量；或在 reparameterize 时返回 (动作, 预 tanh 值) 元组。
        """
        if exploration:
            if reparameterize:
                # 可导采样：actor 损失需要梯度穿过采样
                actions, pretanh = self.dist.rsample(return_pretanh_value=True)
                return actions, pretanh
            else:
                # 不可导采样：只用于跟环境交互
                actions = self.dist.sample()
        else:
            # 确定性策略：直接取均值并压缩（评估时用，保证可复现）
            actions = torch.tanh(self.mean)
        return actions

    def get_log_prob(self, actions, pre_tanh_value):
        """
        计算动作的对数概率（各维度求和），用于 SAC 的熵项

        Args:
            actions: 已压缩的动作。
            pre_tanh_value: tanh 前的 z。

        Returns:
            形状 (batch, 1) 的 log_prob。
        """
        log_prob = self.dist.log_prob(actions, pre_tanh_value=pre_tanh_value)
        return log_prob.sum(dim=1, keepdim=True)

from torch.distributions import Normal, kl_divergence

class sac_agent:
    """
    SAC 智能体，一个个体对应一个 sac_agent
    """
    def __init__(self, model, env_name, env, eval_env, args, our_wandb):
        """
        构建网络、优化器、回放池引用以及日志记录器

        Args:
            model: LLM 模型名（此处不直接用，只为与主脚本签名一致）。
            env_name: 环境名，用于模型保存路径。
            env: 训练环境（带 env_wrapper 包装）。
            eval_env: 评估环境（种子不同，避免评估污染训练分布）。
            args: 全局超参数。
            our_wandb: wandb 句柄；在 Worker 子进程中传 None。
        """
        self.our_wandb= our_wandb
        self.args = args
        self.env = env
        # create eval environment
        self.eval_env = eval_env
        # observation space
        # build up the network that will be used.
        self.total_eval_num = 0
        # 用于统计"RL 策略优于 EA 最优策略"的比例
        self.ea_better = 0
        # 历史遗留：一族 actor（CEM/ES 版本用），当前主流程不使用
        self.pop = []

        for _ in range(args.pop_size):
            self.pop.append(tanh_gaussian_actor(self.env.observation_space.shape[0], self.env.action_space.shape[0], self.args.hidden_size,self.args.log_std_min, self.args.log_std_max))


        # 双 Q 网络（SAC 的 clipped double-Q，取两者最小值抑制过估计）
        self.qf1 = flatten_mlp(self.env.observation_space.shape[0], self.args.hidden_size, self.env.action_space.shape[0])
        self.qf2 = flatten_mlp(self.env.observation_space.shape[0], self.args.hidden_size, self.env.action_space.shape[0])
        # set the target q functions
        # 目标网络：参数靠软更新（tau）跟随 qf1/qf2，用于计算 TD 目标
        self.target_qf1 = copy.deepcopy(self.qf1)
        self.target_qf2 = copy.deepcopy(self.qf2)
        # build up the policy network

        self.actor_net = tanh_gaussian_actor(self.env.observation_space.shape[0], self.env.action_space.shape[0], self.args.hidden_size,self.args.log_std_min, self.args.log_std_max)
        # define the optimizer for them
        self.qf1_optim = torch.optim.Adam(self.qf1.parameters(), lr=self.args.q_lr)
        self.qf2_optim = torch.optim.Adam(self.qf2.parameters(), lr=self.args.q_lr)
        # the optimizer for the policy network
        self.actor_optim = torch.optim.Adam(self.actor_net.parameters(), lr=self.args.p_lr)
        # entorpy target
        # 目标熵（SAC 自动温度调节用）：一般取 -action_dim
        self.target_entropy = -1 * self.env.action_space.shape[0]


        # alpha 用 log 形式参数化，保证 alpha > 0；由它自己的优化器自动调节
        self.log_alpha = torch.zeros(1, requires_grad=True, device='cuda' if self.args.cuda else 'cpu')
        # define the optimizer
        self.alpha_optim = torch.optim.Adam([self.log_alpha], lr=self.args.p_lr)
        # define the replay buffer
        # 注意：LaRes 实际用的共享回放池由主进程创建并传给 Worker，
        # 这里的实例基本不被使用（保留以兼容 sac.py 独立运行）
        self.buffer = replay_buffer(self.args.buffer_size)
        # get the action max
        # 动作上界，用于把 [-1,1] 的策略输出映射回环境的真实动作范围
        self.action_max = self.env.action_space.high
        # if use cuda, put tensor onto the gpu
        if self.args.cuda:
            self.actor_net.cuda()
            self.qf1.cuda()
            self.qf2.cuda()
            self.target_qf1.cuda()
            self.target_qf2.cuda()
        # get the reward recorder and success recorder
        self.reward_recorder = reward_recorder(10)
        self.success_recorder = reward_recorder(10)
        # automatically create the folders to save models
        if not os.path.exists(self.args.save_dir):
            os.mkdir(self.args.save_dir)
        self.model_path = os.path.join(self.args.save_dir, self.args.env_name)
        if not os.path.exists(self.model_path):
            os.mkdir(self.model_path)
        self.previous_print = 0
        self.total_steps = 0
        self.ep_num = 0
        # 历史遗留（CEM/ES 混训）的同步标志
        self.RL2EA = False

        self.rl_index = None

    def _initial_exploration_and_store(self, bufer, reward_function_pop, reward_input_name_pop, exploration_policy='gaussian'):
        """
        用初始策略采样固定步数，并**按多奖励向量**存入共享回放池

        这是 LaRes 真正的预热阶段：
        在主训练循环开始前先攒一批数据，每条样本同时记录所有当前奖励函数的值，
        后续 LLM 改写奖励函数时可以直接对这些样本重新打标签。

        Args:
            bufer: 共享回放池（外部传入的那一个）。
            reward_function_pop: list[callable]，当前种群的奖励函数。
            reward_input_name_pop: list[list[str]]，每个奖励函数需要的变量名列表。
            exploration_policy: 'uniform' 或 'gaussian'。
        """
        obs,_ = self.env.reset()    # 获取环境的动作信息

        store = []
        for _ in range(self.args.init_exploration_steps):
            if exploration_policy == 'uniform':
                # 均匀随机动作（覆盖探索空间最广）
                action = np.random.uniform(-1, 1, (self.env.action_space.shape[0], ))
            elif exploration_policy == 'gaussian':
                # the sac does not need normalize?
                with torch.no_grad():
                    obs_tensor = self._get_tensor_inputs(obs)
                    # generate the policy
                    pi = self.actor_net(obs_tensor)
                    action = get_action_info(pi).select_actions(reparameterize=False)
                    action = action.cpu().numpy()[0]
            # input the action input the environment
            obs_, reward, done, _ = self.env.step(self.action_max * action)
            # org_info 收集环境全部原始量，供奖励函数使用 / 后续重新打标签
            org_info = self.env._env.get_dict()

            other_rewards = []
            # 每个奖励函数对该转移给出一个奖励值
            for index_index, rf in enumerate(reward_function_pop):

                try:
                    input = []
                    # 按该奖励函数声明的参数名，从 org_info 里逐个取变量
                    for name in reward_input_name_pop[index_index]:
                        input.append(org_info[name])
                    # rf 返回 (reward, ...) 元组，取第 0 项
                    other_rewards.append(rf(*input)[0])
                except Exception as e:
                    # 某个奖励函数报错（例如除零、缺变量）时降级为 0，保证训练不中断
                    print("Error in reward function", e)
                    other_rewards.append(0.0)

            # 历史遗留：把环境原始 reward 也塞进奖励向量末尾（旧版行为，当前主流程已不在该函数中追加）
            other_rewards.append(reward)
            # store the episodes
            bufer.add(org_info, obs, action, other_rewards, obs_, float(done))
            #buffer.add(org_info, obs, action, other_rewards, obs_, float(done))
            obs = obs_
            if done:
                # if done, reset the environment
                obs, _ = self.env.reset()
        print("Initial exploration has been finished!")

    def _initial_exploration(self, exploration_policy='gaussian'):
        """
        只采样、不存回放池的初始探索，返回 **org_info 列表**

        这些 org_info 有两个用途：
            1. 作为真实观测样例存成 data.pkl，喂给 LLM 让它看到真实数值范围；
            2. 在子进程里试运行 LLM 生成的奖励函数，验证其不会报错。

        Args:
            exploration_policy: 'uniform' 或 'gaussian'。

        Returns:
            list[dict]: 每步的 org_info。
        """
        # get the action information of the environment
        obs,_ = self.env.reset()

        store = []
        # 固定采样 100 步：足够给 LLM 展示数值范围，又不会浪费预算
        for _ in range(100):
            if exploration_policy == 'uniform':
                action = np.random.uniform(-1, 1, (self.env.action_space.shape[0], ))
            elif exploration_policy == 'gaussian':
                # the sac does not need normalize?
                with torch.no_grad():
                    obs_tensor = self._get_tensor_inputs(obs)
                    # generate the policy
                    pi = self.actor_net(obs_tensor)
                    action = get_action_info(pi).select_actions(reparameterize=False)
                    action = action.cpu().numpy()[0]
            # input the action input the environment
            obs_, reward, done, _ = self.env.step(self.action_max * action)
            # 只记录原始变量字典
            store.append(self.env._env.get_dict())

            # store the episodes
            #self.buffer.add(obs, action, reward, obs_, float(done))
            obs = obs_
            if done:
                # if done, reset the environment
                obs, _ = self.env.reset()
        #print("Initial exploration has been finished!")
        return store

    def _get_tensor_inputs(self, obs):
        """
        把 numpy 观测转成带 batch 维的 float32 张量。

        Args:
            obs: 单条观测（形状 (obs_dim,)）。

        Returns:
            形状 (1, obs_dim) 的张量。
        """
        obs_tensor = torch.tensor(obs, dtype=torch.float32, device='cuda' if self.args.cuda else 'cpu').unsqueeze(0)
        return obs_tensor

    def compute_l2_distance(self, net1, net2):
        """
        计算两个网络**全部参数**之间的平方 L2 距离（可作为正则项防止策略漂移过猛）

        换奖励函数后立刻让个体去追新目标，容易把之前学到的好策略忘掉；
        加一个"不要离精英太远"的约束项可以缓解这种灾难性遗忘。

        Args:
            net1: 网络其一（通常是当前训练网络）。
            net2: 网络其二（通常是精英网络，参数视为常数）。

        Returns:
            标量张量：参数差的平方和。
        """
        l2_distance = 0.0
        for param1, param2 in zip(net1.parameters(), net2.parameters()):
            l2_distance += torch.sum((param1 - param2) ** 2)
        return l2_distance

    def _update_newtork(self, All_buffer, agent_index, elite_index,  dynamic_weight, use_dynamic = False, constraint_kl=False, temp_weight=0.0, elite_net = None, elite_q1 = None, elite_q2 = None):
        """
        执行一次 SAC 梯度更新（Q1、Q2、actor、alpha 全部更新一次）

        这是 LaRes 里所有个体共用的更新函数，区别只在 `agent_index`：
        它决定从这个共享回放池里取哪一个奖励函数对应的那一列奖励

        Args:
            All_buffer: 共享回放池（replay_buffer 实例）。
            agent_index: 本个体对应第几个奖励函数（即取奖励向量的第 index 列）。
            elite_index: 精英个体的索引（配合历史接口的奖励混合）。
            dynamic_weight: 历史接口里的混合权重。
            use_dynamic: 是否使用"本个体+精英"混合奖励（当前主流程传 False）。
            constraint_kl: 是否为"非精英个体"，若是则加参数 L2 约束项防止跑偏。
            temp_weight: 约束项权重（当前传入但未参与计算）。
            elite_net: 精英 actor（constraint_kl=True 时使用）。
            elite_q1: 精英 Q1 网络。
            elite_q2: 精英 Q2 网络。

        Returns:
            tuple: (qf1_loss, qf2_loss, actor_loss, alpha, alpha_loss,
                    actor_fau, q1_fau, q2_fau,
                    kl_return, q1_kl_loss_return, q2_kl_loss_return, time_cost_list)
            —— 前几项用于日志，FAU 是激活单元比例（此处恒为 0.0），
            time_cost_list 是各阶段耗时（性能剖析用）。
        """
        # smaple batch of samples from the replay buffer

        t1 = time.time()
        # if use_dynamic:
        #     obses, actions, rewards, obses_, dones = All_buffer.sample_with_elite(self.args.batch_size, agent_index, elite_index,  dynamic_weight)
        # else:
        # 关键：只取第 agent_index 列奖励 —— 同一批数据、不同个体、不同 MDP
        obses, actions, rewards, obses_, dones = All_buffer.sample(self.args.batch_size, agent_index)
        # preprocessing the data into the tensors, will support GPU later
        obses = torch.tensor(obses, dtype=torch.float32, device='cuda' if self.args.cuda else 'cpu')
        actions = torch.tensor(actions, dtype=torch.float32, device='cuda' if self.args.cuda else 'cpu')
        rewards = torch.tensor(rewards, dtype=torch.float32, device='cuda' if self.args.cuda else 'cpu').unsqueeze(-1)
        obses_ = torch.tensor(obses_, dtype=torch.float32, device='cuda' if self.args.cuda else 'cpu')
        # 1 - done：终止状态的目标值不应包含后续 bootstrapping
        inverse_dones = torch.tensor(1 - dones, dtype=torch.float32, device='cuda' if self.args.cuda else 'cpu').unsqueeze(-1)
        t2 = time.time()
        # start to update the actor network
        actor_fau = 0.0
        q1_fau = 0.0
        q2_fau = 0.0
        t3 = time.time()
        # ---- 第一步：在当前观测上重参数化采样动作，并计算 log_prob ----
        pis = self.actor_net(obses)
        actions_info = get_action_info(pis, cuda=self.args.cuda)
        actions_, pre_tanh_value = actions_info.select_actions(reparameterize=True)
        log_prob = actions_info.get_log_prob(actions_, pre_tanh_value)
        t4 = time.time()
        # ---- 可选：与精英网络的参数距离约束（仅非精英个体启用）----
        if constraint_kl:
            kl_loss = self.compute_l2_distance(self.actor_net, elite_net)
            kl_return = kl_loss.item()
        else:
            kl_loss = 0.0
            kl_return = 0.0

        t5 = time.time()
        # ---- 第二步：自动调节温度 alpha ----
        # alpha 的损失 = -alpha * (log_prob + target_entropy)，让策略熵贴近目标熵
        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
        # use the automatically tuning
        self.alpha_optim.zero_grad()
        alpha_loss.backward()
        self.alpha_optim.step()

        t6 = time.time()
        # get the param
        # alpha = exp(log_alpha)，保证为正
        alpha = self.log_alpha.exp()
        # get the q_value for new actions
        # 双 Q 取最小，抑制过估计
        q_actions_ = torch.min(self.qf1(obses, actions_), self.qf2(obses, actions_))
        # actor 损失：最大化 Q 同时最大化熵 => 最小化 (alpha*log_prob - Q)
        actor_loss = (alpha * log_prob - q_actions_).mean()
        # 约束项权重（此处固定为 1.0，可改成自适应权重）
        factor_weight = 1.0 #(torch.abs(actor_loss)/ (kl_loss + 1e-20)).detach()

        total_actor_loss =  actor_loss  + factor_weight *kl_loss

        t7 = time.time()
        # ---- 第三步：Q 网络损失 ----
        # q value function loss
        q1_value = self.qf1(obses, actions)
        q2_value = self.qf2(obses, actions)
        with torch.no_grad():
            # TD 目标：r + gamma * (1-done) * (min Q'(s',a') - alpha*log π(a'|s'))
            pis_next = self.actor_net(obses_)
            actions_info_next = get_action_info(pis_next, cuda=self.args.cuda)
            actions_next_, pre_tanh_value_next = actions_info_next.select_actions(reparameterize=True)
            log_prob_next = actions_info_next.get_log_prob(actions_next_, pre_tanh_value_next)
            target_q_value_next = torch.min(self.target_qf1(obses_, actions_next_), self.target_qf2(obses_, actions_next_)) - alpha * log_prob_next
            target_q_value = self.args.reward_scale * rewards + inverse_dones * self.args.gamma * target_q_value_next
        t8 = time.time()
        # ---- 可选：Q 网络同样加与精英 Q 的参数距离约束 ----
        if constraint_kl:
            q1_kl_loss = self.compute_l2_distance(self.qf1, elite_q1)
            q2_kl_loss = self.compute_l2_distance(self.qf2, elite_q2)
            q1_kl_loss_return = q1_kl_loss.item()
            q2_kl_loss_return = q2_kl_loss.item()
        else:
            q1_kl_loss = 0.0
            q2_kl_loss = 0.0
            q1_kl_loss_return = 0.0
            q2_kl_loss_return = 0.0
        t9 = time.time()
        # 均方 TD 误差 + 约束项
        qf1_loss = (q1_value - target_q_value).pow(2).mean() +factor_weight* q1_kl_loss
        qf2_loss = (q2_value - target_q_value).pow(2).mean() +factor_weight* q2_kl_loss

        # 原版
        # self.qf1_optim.zero_grad()
        # qf1_loss.backward()
        # self.qf1_optim.step()
        # t10 = time.time()
        # # qf2
        # self.qf2_optim.zero_grad()
        # qf2_loss.backward()
        # self.qf2_optim.step()
        # t11 = time.time()
        # # policy loss
        # # actor 放在最后更新，这样本轮用的是刚更新过的 Q（标准的"晚更新策略"顺序）
        # self.actor_optim.zero_grad()
        # total_actor_loss.backward()
        # self.actor_optim.step()
        # t12 = time.time()
        # 尝试 3
        # actor 必须先反传：total_actor_loss 依赖 qf1/qf2 的输出，
        # 若先执行 qf1_optim.step() 会原地修改 Q 参数、破坏 actor 的计算图，
        # 在某些 torch 版本下会抛 "variable modified by an inplace operation"。
        self.actor_optim.zero_grad()
        total_actor_loss.backward()
        # 【改进 2】梯度范数约束：奖励方差极小时 TD 误差可能放大出巨大梯度，
        # 一旦参数越过 float 表示范围就会变成 NaN 并永久污染该个体。
        torch.nn.utils.clip_grad_norm_(self.actor_net.parameters(), max_norm=10.0)
        self.actor_optim.step()
        t10 = time.time()
        # qf1
        self.qf1_optim.zero_grad()
        qf1_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.qf1.parameters(), max_norm=10.0)   # 【改进 2】
        self.qf1_optim.step()
        t11 = time.time()
        # qf2
        self.qf2_optim.zero_grad()
        qf2_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.qf2.parameters(), max_norm=10.0)   # 【改进 2】
        self.qf2_optim.step()
        t12 = time.time()
        

        # 各阶段耗时（用于分析训练瓶颈）
        time_cost_list =[t12-t11, t11-t10, t10-t9, t9-t8, t8-t7, t7-t6, t6-t5, t5-t4, t4-t3, t3-t2, t2-t1]
        return qf1_loss.item(), qf2_loss.item(), actor_loss.item(), alpha.item(), alpha_loss.item(), actor_fau, q1_fau, q2_fau, kl_return, q1_kl_loss_return, q2_kl_loss_return, time_cost_list

    def _update_target_network(self, target, source):
        """
        目标网络软更新：θ_target ← tau * θ + (1 - tau) * θ_target

        Args:
            target: 目标网络
            source: 在线网络（参数来源）
        """
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(self.args.tau * param.data + (1 - self.args.tau) * target_param.data)

    def _evaluate_agent(self, actor_net, reward_function=None, reward_input_name=None):
        """
        在评估环境上跑多个 episode，统计成功率与奖励

        这是 LaRes 用来给个体"打分"的函数：
            - 成功（success）来自环境自带的判定，是任务真正关心的指标；
            - reward 是环境原始奖励，仅作为全成功为 0 时的次级排序依据；
            - own_reward 是该个体自己奖励函数下的累计值，用来做奖励尺度对齐统计。

        Args:
            actor_net: 待评估的策略网络。
            reward_function: 可选的奖励函数（用于计算 own_reward）。
            reward_input_name: 该奖励函数需要的变量名列表。

        Returns:
            tuple: (平均环境奖励, 平均成功率, 各 episode 的 info 列表, 平均自定义奖励)。
            若动作出现 NaN/Inf 则返回 (None, None, None, None)。
        """
        total_reward = 0
        total_success = 0
        total_own_reward = 0
        all_infos = []
        for _ in range(self.args.eval_episodes):
            obs, _ = self.eval_env.reset()
            episode_reward = 0 
            success_flag = False
            while True:
                with torch.no_grad():
                    obs_tensor = self._get_tensor_inputs(obs)

                    pi = actor_net(obs_tensor)
                    # 评估用确定性动作：exploration=False
                    action = get_action_info(pi, cuda=self.args.cuda).select_actions(exploration=False, reparameterize=False)
                    action = action.detach().cpu().numpy()[0]

                    # 动作出现 NaN/Inf 说明该个体的数值已经发散，标记为坏网络
                    if np.isnan(action).any() or np.isinf(action).any():
                        print(pi)
                        print(action)
                        print("Action contains NaN values.")
                        return None, None ,None, None
                # input the action into the environment
                obs_, reward, done, info = self.eval_env.step(self.action_max * action)

                if reward_function is not None:
                    # 顺便用该个体自己的奖励函数计分（用于尺度对齐统计）
                    org_info = self.eval_env._env.get_dict()
                    input = []
                    for name in reward_input_name:
                        input.append(org_info[name])
                    total_own_reward +=reward_function(*input)[0]

                episode_reward += reward
                # 只要 episode 中任意一步成功，即视为该回合成功
                success_flag = success_flag or info['success']
                if done:
                    break
                obs = obs_

            all_infos.append(copy.deepcopy(info))
            total_reward += episode_reward
            total_success += 1 if success_flag else 0

        return total_reward / self.args.eval_episodes, total_success / self.args.eval_episodes, all_infos, total_own_reward/self.args.eval_episodes
