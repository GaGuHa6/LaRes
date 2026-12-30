"""
LaRes —— “沙箱验证” 脚本

作用：本文件内容将会被 “追加” 到生成的奖励函数代码后，然后启动一个独立子进程运行它
"""
import inspect
# ⚠️ 这一行在"独立运行本文件"时会因 compute_reward 未定义而报 NameError；
#    它只在被追加到临时文件末尾（前面已定义 compute_reward）时才有意义。
#    这是原仓库的写法，保留以保持行为一致。

# print(function_code)
import numpy as np
import ast
from numpy import array
import pickle

function_code = inspect.getsource(compute_reward)

def is_pure_float(value):
    """
    判断返回值是否是一个"干净的 float 标量"。

    奖励函数约定返回 (reward, 组成项...)，其中 reward 必须是 python float。
    这里显式排除 numpy 数组与 list —— 它们会让后续 reward_list 的元素变成容器类型。

    Args:
        value: 待检查的返回值。

    Returns:
        bool: 是纯 float 则为 True。
    """
    # 判断是否是float类型且不是numpy数组或list
    if isinstance(value, float):
        return True
    elif isinstance(value, np.ndarray):  # 如果是numpy数组类型
        return False
    elif isinstance(value, list):  # 如果是list类型
        return False
    return False

import argparse
# 解析命令行：path 为 data.pkl 的路径
parse = argparse.ArgumentParser()
parse.add_argument('path', type=str)
args = parse.parse_args()
# 载入真实 org_info 样本列表
with open(args.path, 'rb') as f:
    temp_org_info_list = pickle.load(f)

# 解析 compute_reward 的源码，取出形参名
tree = ast.parse(function_code)

input_name = None
for node in tree.body:
    if isinstance(node, ast.FunctionDef):
        function_name = node.name
        args = [arg.arg for arg in node.args.args]
        if function_name == "compute_reward":
            input_name = args
#        print(f'函数名：{function_name}')
#        print(f'输入参数：{args}')
#        print('---')

# 用每一条真实样本试跑奖励函数
for temp_org_info in temp_org_info_list:
    input = []
    # 按形参名从 org_info 里取变量（形参名必须与 get_dict() 的键一致）
    for name in input_name:
        input.append(temp_org_info[name])

    res = compute_reward(*input)

    # 检查返回值第 0 项是否为标量
    if is_pure_float(res[0]) is False:
        print("Error: The return of the reward function does not follow the original format. Please ensure that the first element of the return (i.e., reward) is a scalar, not any other type of element.")
        exit()

    #print("Results", res)
# 只有全部样本都跑通且格式正确，主进程才会看到 "Success!"
print("Success!")