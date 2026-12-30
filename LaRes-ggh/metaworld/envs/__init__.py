"""
【MetaWorld 环境子包】

这里只导出两个"目标隐藏 / 目标可见"的派生环境注册表。
LaRes **不使用**它们 —— LaRes 直接从 env_dict.ALL_V2_ENVIRONMENTS 取环境类
（见 utils.make_metaworld_env），然后只做 NormalizedBoxEnv + TimeLimit 包装。

⚠️ 本文件属于内嵌的第三方 MetaWorld 代码，LaRes 未作修改。
"""

from metaworld.envs.mujoco.env_dict import (
    ALL_V2_ENVIRONMENTS_GOAL_HIDDEN,
    ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE,
)

__all__ = ["ALL_V2_ENVIRONMENTS_GOAL_HIDDEN", "ALL_V2_ENVIRONMENTS_GOAL_OBSERVABLE"]