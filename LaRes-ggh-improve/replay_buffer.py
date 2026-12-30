"""
共享回放池
"""

import numpy as np
import random

class replay_buffer:

    
    def __init__(self, memory_size):
        """
        初始化回放池

        Args：
            memory_size: 回放池的大小，写满则从头覆盖
        """
        self.storge = []
        self.memory_size = memory_size  # 这里需要增加个校验，确保 memory_size 大于 0
        self.next_idx = 0

    
    def add(self, org_info, obs, action, reward_list, obs_, done):
        """
        新增一条样本

        Args：
            org_info: dice，环境暴露的全部原始变量（tcp、obj、_target_pos 等）
            obs: 观测值
            action: 归一化后的动作
            reward_list: list[float]，所有奖励函数对该条样本给出的奖励值，长度 = 种群规模（+1）
            obs_: 下一观测
            done: 是否终止
        """
        data = (org_info, obs, action, reward_list, obs_, done)
        if self.next_idx >= len(self.storge):   # 未写满，追加
            self.storge.append(data)
        else:   # 已写满，覆盖
            self.storge[self.next_idx] = data
        self.next_idx = (self.next_idx + 1) % self.memory_size

    
    
    def get_length(self):
        """
        获取当前回放池中样本数量
        """
        return len(self.storge)

    
    
    def _encode_sample(self, idx, index):
        """
        按索引 idx 取出样本，并挑出第 index 个奖励函数的奖励值
        # 确保 同一批 (s,a) 数据在不同个体中呈现不同 MDP

        Args：
            idx: 样本索引
            index: 奖励函数索引
        Returns：
            tuple(obses, actions, rewards, obses_, dones)
        """
        obses, actions, rewards, obses_, dones = [], [], [], [], []

        for i in idx:
            data = self.storge[i]
            _, obs, action, reward_list, obs_, done = data
            obses.append(np.array(obs, copy=False))
            actions.append(np.array(action, copy=False))
            rewards.append(reward_list[index])
            obses_.append(np.array(obs_, copy=False))
            dones.append(done)
        return np.array(obses), np.array(actions), np.array(rewards), np.array(obses_), np.array(dones)

    def sample(self, batch_size, index):
        """
        从回放池有放回均匀随机采样一个 batch    # 这是 SAC 的标准做法

        Args：
            batch_size: 采样样本数量
            index: 使用第几个奖励函数的奖励
        Returns：
            同 _encode_sample 返回的 tuple(obs, actions, rewards, next_obs, dones)
        """
        idxes = [random.randint(0, len(self.storge) - 1) for _ in range(batch_size)]
        return self._encode_sample(idxes, index)

    def sample_data_for_fau(self, batch_size, index):
        """
        用于计算激活单元比例（FAU）的采样：尽量不重复地取 batch
        # 与 sample() 的区别：“无放回”，样本不足时全取，避免重复计数导致失真

        Args：
            batch_size: 采样样本数量
            index: 使用第几个奖励函数的奖励
        Returns：
            同 _encode_sample 返回的 tuple(obs, actions, rewards, next_obs, dones)
        """
        if len(self.stoage) > batch_size:
            # 无放回采样：样本更"分散"，FAU 统计更准
            idxes = random.sample(list(range(len(self.storge))), batch_size)
        else:
            # 样本不足则全取
            idxes = list(range(len(self.storge)))
        return self._encode_sample(idxes, index)