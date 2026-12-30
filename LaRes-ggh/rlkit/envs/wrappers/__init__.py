"""
LaRes — rlkit 环境包装器子包。

LaRes 只依赖这里的两样东西：
    NormalizedBoxEnv —— 把动作空间标准化到 [-1, 1]，供 SAC 策略使用
    ProxyEnv         —— 透明代理基类，使 `env._env` 能穿透到 MetaWorld 原始环境

这两个类被 utils.make_metaworld_env 使用，构建出训练 / 评估环境。
"""

from rlkit.envs.wrappers.normalized_box_env import NormalizedBoxEnv
from rlkit.envs.proxy_env import ProxyEnv


__all__ = [
    'NormalizedBoxEnv',
    'ProxyEnv',
]