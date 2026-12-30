"""
命令行参数定义
"""

import argparse

def get_args():
    """
    解析并在全局构建训练所需的全部命令行参数

    Returns：
        argparse.Namespace：所有参数组成的命名空间对象，主脚本通过 `args.xxx` 访问
    """

    p = argparse.ArgumentParser()

    # ---------- 运行基础 ----------
    p.add_argument('--env-name', type=str, default='window-close-v2')
    p.add_argument('--total-timesteps', type=int, default=int(1e6))
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--cuda', action='store_true')
    p.add_argument('--hidden-size', type=int, default=256)

    # ---------- SAC ----------
    p.add_argument('--q-lr', type=float, default=3e-4)
    p.add_argument('--p-lr', type=float, default=3e-4)
    p.add_argument('--gamma', type=float, default=0.99)
    p.add_argument('--tau', type=float, default=5e-3)
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--log-std-min', type=float, default=-20)
    p.add_argument('--log-std-max', type=float, default=2)
    p.add_argument('--target-update-interval', type=int, default=1)
    p.add_argument('--update-cycles', type=int, default=1)
    p.add_argument('--reward-scale', type=float, default=1.0)
    p.add_argument('--eval-episodes', type=int, default=10)

    # ---------- 回放池与探索 ----------
    p.add_argument('--buffer-size', type=int, default=int(1e5))       # 默认调小
    p.add_argument('--init-exploration-steps', type=int, default=int(1e3))
    p.add_argument('--init-exploration-policy', type=str, default='uniform')
    p.add_argument('--episode-length', type=int, default=150)

    # ---------- LLM 奖励搜索 ----------
    p.add_argument('--model', type=str, default='gpt-4o-mini')
    # p.add_argument('--model', type=str, default='deepseek-v4.1-flash-1017')  # 这里改为 deepseek
    p.add_argument('--LLM_freq', type=int, default=200000)            # ✅ 修复

    # ---------- 进化 / 调度 ----------
    p.add_argument('--pop_size', type=int, default=5)
    p.add_argument('--elite-num', type=int, default=1)                # 统一用连字符
    p.add_argument('--windows-length', type=int, default=500)
    p.add_argument('--inter-loop-freq', type=int, default=int(1e6))   # ✅ 修复 + 改名
    p.add_argument('--buffer-transfer', type=int, default=0)

    # ---------- 日志 ----------
    p.add_argument('--display-interval', type=int, default=int(1e4))
    p.add_argument('--save-dir', type=str, default='saved_models/')

    return p.parse_args()