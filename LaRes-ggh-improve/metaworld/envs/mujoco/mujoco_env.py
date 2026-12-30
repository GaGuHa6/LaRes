"""
【MetaWorld 工具装饰器：确保 set_task 已被调用】

MetaWorld 的环境要求先调用 `env.set_task(...)` 才能使用。
用这个装饰器包住需要任务状态的属性/方法，可提前给出清晰的报错。

LaRes 绕过了这道检查：在 utils.make_metaworld_env 里直接设
    env._set_task_called = True
    env._freeze_rand_vec = False
因为 LaRes 使用的是"默认任务"（每个环境类自带正确的默认 task_id），
不需要再显式 set_task。

⚠️ 本文件属于内嵌的第三方 MetaWorld 代码，LaRes 未作修改。
"""


def _assert_task_is_set(func):
    """包装 func：若环境尚未 set_task，则抛 RuntimeError。

    Args:
        func: 被装饰的函数（其第一个参数必须是环境实例 self）。

    Returns:
        callable: 包装后的函数。
    """
    def inner(*args, **kwargs):
        # args[0] 即 self（环境实例）
        env = args[0]
        if not env._set_task_called:
            raise RuntimeError(
                "You must call env.set_task before using env." + func.__name__
            )
        return func(*args, **kwargs)

    return inner