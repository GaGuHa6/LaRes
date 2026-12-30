"""
LaRes —— 动作空间标准化包装器

作用：把环境原始的动作空间（比如 Sawyer 末端的 delta_xyz + gripper，各维范围不同）
统一映射到 [-1, 1]。这样 SAC 策略只需输出 tanh 值，不必关心每个任务的动作范围差异，
同一套超参才能跨任务通用。
"""
import numpy as np
from gym.spaces import Box

from rlkit.envs.proxy_env import ProxyEnv

class NormalizedBoxEnv(ProxyEnv):
    """
     Normalize action to in [-1, 1]
    """
    def __init__(self, env, reward_scale=1., obs_mean=None, obs_std=None,):
        """
        构造包装器

        Args:
            env: 被包装的环境。
            reward_scale: 奖励缩放系数（LaRes 传默认 1.0，不缩放）。
            obs_mean: 观测均值；与 obs_std 同时为 None 时关闭观测归一化。
            obs_std: 观测标准差。
        """
        ProxyEnv.__init__(self, env)
        # 只有显式给了 mean/std 才做观测归一化
        self._should_normalize = not (obs_mean is None and obs_std is None)
        if self._should_normalize:
            # 缺省时用 0 / 1（等价于不改变观测）
            if obs_mean is None:
                obs_mean = np.zeros_like(env.observation_space.low)
            else:
                obs_mean = np.array(obs_mean)
            if obs_std is None:
                obs_std = np.ones_like(env.observation_space.low)
            else:
                obs_std = np.array(obs_std)
        self._reward_scale = reward_scale
        self._obs_mean = obs_mean
        self._obs_std = obs_std
        # 把动作空间替换成 [-1, 1] 的方盒（各维都是 -1 ~ 1）
        ub = np.ones(self._wrapped_env.action_space.shape)
        self.action_space = Box(-1 * ub, ub)

    def estimate_obs_stats(self, obs_batch, override_values=False):
        """
        从一批观测中估计均值/方差（用于启用观测归一化时）

        Args:
            obs_batch: 形状 (N, obs_dim) 的观测批。
            override_values: 若已设置过统计量，必须为 True 才允许覆盖。

        Raises:
            Exception: 已设置过统计量且未指定覆盖时抛出。
        """
        if self._obs_mean is not None and not override_values:
            raise Exception("Observation mean and std already set. To "
                            "override, set override_values to True.")
        self._obs_mean = np.mean(obs_batch, axis=0)
        self._obs_std = np.std(obs_batch, axis=0)

    def _apply_normalize_obs(self, obs):
        """
        (obs - mean) / (std + eps)，加 eps 防止除零
        """
        return (obs - self._obs_mean) / (self._obs_std + 1e-8)

    def step(self, action):
        """
        把 [-1,1] 动作映射为环境真实动作，执行一步后把 5 元组归一成 4 元组

        Args:
            action: 归一化动作，形状 action_space.shape，取值 [-1, 1]。

        Returns:
            tuple: (next_obs, scaled_reward, done, info)。
                   done = terminated or truncated（把两步式终止合并成一个）。

        映射公式：scaled = lb + (a + 1) / 2 * (ub - lb)
        即把 [-1,1] 线性拉伸到 [lb, ub]。
        """
        lb = self._wrapped_env.action_space.low
        ub = self._wrapped_env.action_space.high
        scaled_action = lb + (action + 1.) * 0.5 * (ub - lb)
        # 数值误差可能略微越界，裁剪一下
        scaled_action = np.clip(scaled_action, lb, ub)

        wrapped_step = self._wrapped_env.step(scaled_action)
        # gymnasium 风格返回 5 元组 (obs, reward, terminated, truncated, info)
        next_obs, reward, terminated, truncated, info = wrapped_step
        # next_obs, reward, done, info = wrapped_step
        # 合并终止信号：任一为真即 episode 结束
        done = terminated or truncated
        if self._should_normalize:
            next_obs = self._apply_normalize_obs(next_obs)
        return next_obs, reward * self._reward_scale, done, info

    def __str__(self):
        """
        打印形式：Normalized: 原环境
        """
        return "Normalized: %s" % self._wrapped_env