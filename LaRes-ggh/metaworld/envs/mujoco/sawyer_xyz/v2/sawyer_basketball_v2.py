"""
【MetaWorld 任务示例：basketball-v2 —— 顺便演示 get_dict() 怎么实现】

这是 LaRes 使用的一种典型任务文件。阅读它有助于理解三件事：

1. 环境类结构
     SawyerBasketballEnvV2(SawyerXYZEnv)
         compute_reward(action, obs)  —— 环境**原本**的人工奖励（LaRes 会把它当作先验
                                        或完全忽略，取决于用 with_init 还是 from_scratch）
         _get_obs() / reset_model()   —— 观测与重置逻辑
         evaluate_state()             —— 返回 (reward, info)，info 里含 success

2. ★ get_dict()（第 111 行）—— LaRes 的关键接口
     它把环境内部状态打包成一个字典返回给 LaRes：
         keys = 奖励函数可用的"变量名"，values = 当前时刻的真实数值。
     LaRes 生成的 compute_reward 的形参名，必须与这里的 key 一一对应；
     主脚本会在每一步调用 `env._env.get_dict()` 并按形参名取值。

     ★★ 特别注意：并非所有任务都实现了 get_dict()。
        只有下面 14 个 v2 任务有（也就是 README 里「With Initialization」列出的任务）：
            basketball / button-press-topdown / coffee-pull / coffee-push /
            dial-turn / hammer / hand-insert / peg-insertion-side /
            peg-unplug-side / pick-out-of-hole / push-back / reach /
            soccer / sweep-into-goal
        其余任务（如 window-close-v2）虽然也出现在 from_scratch 的任务表里，
        但它们的 get_dict() 会落到基类并抛 NotImplementedError。
        若你要新增任务，参考本方法补一个 get_dict() 是必须的一步。

3. 人工奖励的设计模式
     reward_utils.tolerance(...) 构造"到达/在位置"这类连续分项，
     reward_utils.hamacher_product(...) 把多个分项"软与"成一个总奖励。
     LLM 被要求在 prompt 里复用同一套工具函数写新奖励。

⚠️ 本文件属于内嵌的第三方 MetaWorld 代码，LaRes 未改动其实现。
"""
import mujoco
import numpy as np
from gymnasium.spaces import Box

from metaworld.envs import reward_utils
from metaworld.envs.asset_path_utils import full_v2_path_for
from metaworld.envs.mujoco.sawyer_xyz.sawyer_xyz_env import (
    SawyerXYZEnv,
    _assert_task_is_set,
)

import copy
class SawyerBasketballEnvV2(SawyerXYZEnv):
    PAD_SUCCESS_MARGIN = 0.06
    TARGET_RADIUS = 0.08

    def __init__(self, tasks=None, render_mode=None):
        hand_low = (-0.5, 0.40, 0.05)
        hand_high = (0.5, 1, 0.5)
        obj_low = (-0.1, 0.6, 0.0299)
        obj_high = (0.1, 0.7, 0.0301)
        goal_low = (-0.1, 0.85, 0.0)
        goal_high = (0.1, 0.9 + 1e-7, 0.0)

        super().__init__(
            self.model_name,
            hand_low=hand_low,
            hand_high=hand_high,
            render_mode=render_mode,
        )

        if tasks is not None:
            self.tasks = tasks

        self.init_config = {
            "obj_init_angle": 0.3,
            "obj_init_pos": np.array([0, 0.6, 0.03], dtype=np.float32),
            "hand_init_pos": np.array((0, 0.6, 0.2), dtype=np.float32),
        }
        self.goal = np.array([0, 0.9, 0])
        self.obj_init_pos = self.init_config["obj_init_pos"]
        self.obj_init_angle = self.init_config["obj_init_angle"]
        self.hand_init_pos = self.init_config["hand_init_pos"]

        self._random_reset_space = Box(
            np.hstack((obj_low, goal_low)),
            np.hstack((obj_high, goal_high)),
        )
        self.goal_space = Box(
            np.array(goal_low) + np.array([0, -0.083, 0.2499]),
            np.array(goal_high) + np.array([0, -0.083, 0.2501]),
        )

    @property
    def model_name(self):
        return full_v2_path_for("sawyer_xyz/sawyer_basketball.xml")

    @_assert_task_is_set
    def evaluate_state(self, obs, action):
        obj = obs[4:7]
        (
            reward,
            tcp_to_obj,
            tcp_open,
            obj_to_target,
            grasp_reward,
            in_place_reward,
        ) = self.compute_reward(action, obs)

        info = {
            "success": float(obj_to_target <= self.TARGET_RADIUS),
            "near_object": float(tcp_to_obj <= 0.05),
            "grasp_success": float(
                (tcp_open > 0) and (obj[2] - 0.03 > self.obj_init_pos[2])
            ),
            "grasp_reward": grasp_reward,
            "in_place_reward": in_place_reward,
            "obj_to_target": obj_to_target,
            "unscaled_reward": reward,
        }

        return reward, info

    def _get_id_main_object(self):
        return self.unwrapped.model.geom_name2id("objGeom")

    def _get_pos_objects(self):
        return self.get_body_com("bsktball")

    def _get_quat_objects(self):
        return self.data.body("bsktball").xquat

    def reset_model(self):
        self._reset_hand()
        self.prev_obs = self._get_curr_obs_combined_no_goal()
        goal_pos = self._get_state_rand_vec()
        basket_pos = goal_pos[3:]
        while np.linalg.norm(goal_pos[:2] - basket_pos[:2]) < 0.15:
            goal_pos = self._get_state_rand_vec()
            basket_pos = goal_pos[3:]
        self.obj_init_pos = np.concatenate((goal_pos[:2], [self.obj_init_pos[-1]]))
        self.model.body_pos[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "basket_goal")
        ] = basket_pos
        self._target_pos = self.data.site_xpos[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "goal")
        ]
        self._set_obj_xyz(self.obj_init_pos)
        return self._get_obs()

    def get_dict(self):
        one_dict = {"init_tcp": self.init_tcp, "obj_init_pos": self.obj_init_pos,
                    "TARGET_RADIUS": self.TARGET_RADIUS,
                    "_target_pos": self._target_pos, "tcp_center": self.tcp_center,
                    "left_pad": self.get_body_com("leftpad"),
                    "right_pad": self.get_body_com("rightpad"), "obs": self.obs,
                    "action": self.action}
        return copy.deepcopy(one_dict)

    def compute_reward(self, action, obs):
        obj = obs[4:7]
        # Force target to be slightly above basketball hoop
        target = self._target_pos.copy()
        target[2] = 0.3

        # Emphasize Z error
        scale = np.array([1.0, 1.0, 2.0])
        target_to_obj = (obj - target) * scale
        target_to_obj = np.linalg.norm(target_to_obj)
        target_to_obj_init = (self.obj_init_pos - target) * scale
        target_to_obj_init = np.linalg.norm(target_to_obj_init)

        in_place = reward_utils.tolerance(
            target_to_obj,
            bounds=(0, self.TARGET_RADIUS),
            margin=target_to_obj_init,
            sigmoid="long_tail",
        )
        tcp_opened = obs[3]
        tcp_to_obj = np.linalg.norm(obj - self.tcp_center)

        object_grasped = self._gripper_caging_reward(
            action,
            obj,
            object_reach_radius=0.01,
            obj_radius=0.025,
            pad_success_thresh=0.06,
            xz_thresh=0.005,
            high_density=True,
        )
        if (
            tcp_to_obj < 0.035
            and tcp_opened > 0
            and obj[2] - 0.01 > self.obj_init_pos[2]
        ):
            object_grasped = 1
        reward = reward_utils.hamacher_product(object_grasped, in_place)

        if (
            tcp_to_obj < 0.035
            and tcp_opened > 0
            and obj[2] - 0.01 > self.obj_init_pos[2]
        ):
            reward += 1.0 + 5.0 * in_place
        if target_to_obj < self.TARGET_RADIUS:
            reward = 10.0
        return (reward, tcp_to_obj, tcp_opened, target_to_obj, object_grasped, in_place)


class TrainBasketballv2(SawyerBasketballEnvV2):
    tasks = None

    def __init__(self):
        SawyerBasketballEnvV2.__init__(self, self.tasks)

    def reset(self, seed=None, options=None):
        return super().reset(seed=seed, options=options)


class TestBasketballv2(SawyerBasketballEnvV2):
    tasks = None

    def __init__(self):
        SawyerBasketballEnvV2.__init__(self, self.tasks)

    def reset(self, seed=None, options=None):
        return super().reset(seed=seed, options=options)
