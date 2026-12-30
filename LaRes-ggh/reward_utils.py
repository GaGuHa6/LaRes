"""
奖励工具库

作用：LLM 在生成奖励函数时，将物理量换算成 0~1 分数的工具箱
"""

import numpy as np

# 当举例恰好等于 margin 时的输出值，用于标定衰减曲线的“坡度”
_DEFAULT_VALUE_AT_MARGIN = 0.1

def _sigmoids(x, value_at_1, sigmoid):
    """
    返回在 x==0 处为 1，随 |x| 增大而衰减至 0 的平滑函数
    作用：内部工具，决定“衰减曲线形状”，因为不同任务对于“稀疏/稠密”的需求不同，所以有不同形状供选择

    Args：
        x：标量或 numpy 数组（通常是"归一化后的超界距离"）
        value_at_1：(0,1) 之间的浮点数，指定 x==1 时的输出值
        sigmoid：字符串，选择衰减函数类型

    Returns：
        numpy 数组，取值在 [0.0, 1.0]

    Raises：
        ValueError：若 value_at_1 不在合法范围（校验已被注释掉，见下）
        ValueError：若 sigmoid 类型未知
    
    多种可选的 sigmoid：
        gaussian      —— 高斯钟形，最平滑，衰减快
        hyperbolic    —— 1/cosh，尾部比高斯重
        long_tail     —— 1/(x²+1)，幂律长尾，远处不会立刻归零
        reciprocal    —— 1/(|x|+1)，更慢的衰减
        cosine        —— 余弦窗口，紧支撑（超出支撑集直接 0）
        linear        —— 线性衰减，紧支撑
        quadratic     —— 二次衰减，紧支撑
        tanh_squared  —— 1 - tanh²，光滑且紧支撑
    """
#    if sigmoid in ("cosine", "linear", "quadratic"):
#        if not 0 <= value_at_1 < 1:
#            raise ValueError(
#                "`value_at_1` must be nonnegative and smaller than 1, "
#                "got {}.".format(value_at_1)
#            )
#    else:
#        if not 0 < value_at_1 < 1:
#            raise ValueError(
#                "`value_at_1` must be strictly between 0 and 1, "
#                "got {}.".format(value_at_1)
#            )
    # 注：以上范围校验被注释掉，是为了让 LLM 生成的奖励函数即便传入
    #     value_at_1=0 或 1 也不会直接抛异常（宽容执行，避免整轮生成作废）。

    if sigmoid == "gaussian":
        # 反解尺度：使 exp(-0.5*(1*scale)^2) == value_at_1
        scale = np.sqrt(-2 * np.log(value_at_1))
        return np.exp(-0.5 * (x * scale) ** 2)

    elif sigmoid == "hyperbolic":
        # 1/cosh，反解 arccosh(1 / value_at_1)
        scale = np.arccosh(1 / value_at_1)
        return 1 / np.cosh(x * scale)

    elif sigmoid == "long_tail":
        # 幂律长尾：远处衰减慢，适合"接近但不精确"的引导
        scale = np.sqrt(1 / value_at_1 - 1)
        return 1 / ((x * scale) ** 2 + 1)

    elif sigmoid == "reciprocal":
        # 更慢的倒数衰减
        scale = 1 / value_at_1 - 1
        return 1 / (abs(x) * scale + 1)

    elif sigmoid == "cosine":
        # 余弦窗：|scaled_x| >= 1 时直接为 0（紧支撑）
        scale = np.arccos(2 * value_at_1 - 1) / np.pi
        scaled_x = x * scale
        return np.where(abs(scaled_x) < 1, (1 + np.cos(np.pi * scaled_x)) / 2, 0.0)

    elif sigmoid == "linear":
        # 线性衰减，紧支撑
        scale = 1 - value_at_1
        scaled_x = x * scale
        return np.where(abs(scaled_x) < 1, 1 - scaled_x, 0.0)

    elif sigmoid == "quadratic":
        # 二次衰减，紧支撑，起点更"平"
        scale = np.sqrt(1 - value_at_1)
        scaled_x = x * scale
        return np.where(abs(scaled_x) < 1, 1 - scaled_x**2, 0.0)

    elif sigmoid == "tanh_squared":
        # 1 - tanh^2 = sech^2，光滑且紧支撑
        scale = np.arctanh(np.sqrt(1 - value_at_1))
        return 1 - np.tanh(x * scale) ** 2

    else:
        raise ValueError(f"Unknown sigmoid type {sigmoid!r}.")

def tolerance(
    x,
    bounds = (0.0, 0.0),
    margin = 0.0,
    sigmoid="gaussian",
    value_at_margin=_DEFAULT_VALUE_AT_MARGIN,
):
    """
    构造稠密奖励最常用的函数，判断 x 是否“达标”，并给出一个平滑的达标程度

    作用：x 在 bounds 内返回 1，出界则按 sigmoid 平滑衰减

    Args：
        x：标量或 numpy 数组，通常是某种“误差”或“距离”
        bounds：容忍区间
        margin：控制出界后衰减的陡峭程度
        sigmoid：衰减曲线类型
        value_at_margin：margin 处的输出值
    Return：
        float 或 numpy 数组

    Raises：
        ValueError：bounds 下界大于上界
        ValueError：margin 为负（此处先取绝对值，故实际上不会触发）
    """
    lower, upper = bounds
    if lower > upper:
        raise ValueError("Lower bound must be <= upper bound.")

    # 取绝对值：容忍调用方传入负 margin
    current_margin = np.abs(margin)
    if current_margin < 0:
        raise ValueError(f"`margin` must be non-negative. Current value: {current_margin}")

    # 逐元素判断是否在界内
    in_bounds = np.logical_and(lower <= x, x <= upper)
    if current_margin == 0:
        # 硬阈值模式：界内 1、界外 0
        value = np.where(in_bounds, 1.0, 0.0)
    else:
        # 归一化出界距离 d = 到最近边界的距离 / margin
        #   x 小于下界时分母为 lower - x；否则为 x - upper
        d = np.where(x < lower, lower - x, x - upper) / margin
        # 界内保持 1，界外按 sigmoid 衰减
        value = np.where(in_bounds, 1.0, _sigmoids(d, value_at_margin, sigmoid))

    # 标量输入返回 python float，数组输入返回数组
    return float(value) if np.isscalar(x) else value

def rect_prism_tolerance(curr, zero, one):
    """
    盒状区域体积奖励，计算 curr 是否位于由 zero/one 两个对角点张成的长方体区域内
    作用：用于"把物体移动到某个盒状目标区域"类任务，属于体积式奖励（volume reward）

    Args：
        curr(np.ndarray)：待评估的点，形状 (3,)。
        zero(np.ndarray)：长方体一个角，该点奖励为 0，形状 (3,)。
        one(np.ndarray)：zero 的对角点，该点奖励为 1，形状 (3,)。

    Returns：
        float：若在长方体内部，返回按三个轴向归一化位置的乘积（一个 [0,1] 的软指标）；若在外部返回 1.0
    """
    def in_range(a, b, c):
        """判断标量 a 是否落在 b 与 c 之间（不要求 b <= c）。"""
        return float(b <= a <= c) if c >= b else float(c <= a <= b)

    # 三个轴都必须落在区间内
    in_prism = (
        in_range(curr[0], zero[0], one[0])
        and in_range(curr[1], zero[1], one[1])
        and in_range(curr[2], zero[2], one[2])
    )
    if in_prism:
        diff = one - zero
        # 三个轴向上的归一化进度，乘积作为"越靠近 one 角越好"的指标
        x_scale = (curr[0] - zero[0]) / diff[0]
        y_scale = (curr[1] - zero[1]) / diff[1]
        z_scale = (curr[2] - zero[2]) / diff[2]
        return x_scale * y_scale * z_scale
        # return 0.01
    else:
        return 1.0

def hamacher_product(a, b):
    """
    Hamacher T-范数乘积
    作用：将多个 0~1 的分数合成一个，语义是“都做到才算数”，避免了直接使用乘法计算导致的梯度消失
    """
    # 校验已注释，避免 LLM 生成的代码直接崩
    #if not ((0.0 <= a <= 1.0) and (0.0 <= b <= 1.0)):
    #    raise ValueError("a and b must range between 0 and 1")

    denominator = a + b - (a * b)
    # 分母为 0（a=b=0）时直接返回 0，避免除零
    h_prod = ((a * b) / denominator) if denominator > 0 else 0

    # 断言保证输出仍在 [0,1]，数值误差下可能略微越界，加 assert 便于早期发现问题
    assert 0.0 <= h_prod <= 1.0
    return h_prod