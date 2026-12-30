"""
LaRes — rlkit 环境包装器的最小化实现。

LaRes 只需要 rlkit 里的两个东西，因此这里只保留了必需的代码（而不是引入整个 rlkit）：

    ProxyEnv         —— 代理环境基类：把 reset/step 等调用原样转发给被包装的环境，
                        并用 __getattr__ 兜底转发其他属性。
                        这样一来，`env._env` 就能一路穿透到 MetaWorld 原始环境，
                        LaRes 正是靠 `env._env.get_dict()` 拿到全部物理量。

    NormalizedBoxEnv —— 把动作空间标准化到 [-1, 1]，SAC 策略因此可以统一输出 tanh 值。

调用链（LaRes 中）：
    env_wrapper( TimeLimit( NormalizedBoxEnv( MetaWorldEnv ) ) )
        └─ 最外层 env_wrapper     按 episode_length 截断
        └─ TimeLimit              按 max_path_length 截断
        └─ NormalizedBoxEnv       动作 [-1,1] ↔ 真实动作范围
        └─ ProxyEnv               基类
"""
from gym import Env

class ProxyEnv(Env):
    """
    把环境接口原样转发给被包装的环境（透明代理）

    继承 gym.Env（原仓库为 gym 0.21 左右的 API），并实现
        __getattr__  —— 未定义的属性转发给 wrapped_env
        __getstate__ / __setstate__ —— 优化 pickle 行为（见方法注释）
    """
    def __init__(self, wrapped_env):
        """
        记录被包装环境，并同步动作/观测空间。

        Args:
            wrapped_env: 真正干活的环境实例。
        """
        self._wrapped_env = wrapped_env
        self.action_space = self._wrapped_env.action_space
        self.observation_space = self._wrapped_env.observation_space

    @property
    def wrapped_env(self):
        """
        对外暴露被包装环境（只读属性）
        """
        return self._wrapped_env

    def reset(self, **kwargs):
        """
        转发 reset
        """
        return self._wrapped_env.reset(**kwargs)

    def step(self, action):
        """
        转发 step
        """
        return self._wrapped_env.step(action)

    def render(self, *args, **kwargs):
        """
        转发 render
        """
        return self._wrapped_env.render(*args, **kwargs)

    @property
    def horizon(self):
        """
        转发 horizon（环境单回合最大步数）
        """
        return self._wrapped_env.horizon

    def terminate(self):
        """
        若被包装环境支持 terminate（MuJoCo 需要释放上下文），则转发
        """
        if hasattr(self.wrapped_env, "terminate"):
            self.wrapped_env.terminate()

    def __getattr__(self, attr):
        """
        属性穿透：本类没定义的属性（如 _env、get_dict 等）转发给被包装环境

        这是 LaRes 能写 `env._env.get_dict()` 的关键机制。
        对 '_wrapped_env' 自身抛出 AttributeError，防止初始化阶段的无限递归。
        """
        if attr == '_wrapped_env':
            raise AttributeError()
        return getattr(self._wrapped_env, attr)

    def __getstate__(self):
        """
        This is useful to override in case the wrapped env has some funky
        __getstate__ that doesn't play well with overriding __getattr__.
        The main problematic case is/was gym's EzPickle serialization scheme.
        :return:

        直接返回自身 __dict__，避免 __getattr__ 的穿透干扰 pickle 过程。
        """
        return self.__dict__

    def __setstate__(self, state):
        """
        反序列化：直接更新 __dict__
        """
        self.__dict__.update(state)

    def __str__(self):
        """
        打印时显示为 Proxy(XxxEnv) 形式，便于日志阅读
        """
        return '{}({})'.format(type(self).__name__, self.wrapped_env)