"""
【MetaWorld 资产路径工具】

把环境里引用的 XML / 网格资源文件名解析成 assets_v1 / assets_v2 目录下的绝对路径。
各任务环境在构造时用它定位自己的模型文件，例如
    full_v2_path_for("sawyer_xyz/sawyer_window.xml")

⚠️ 本文件属于内嵌的第三方 MetaWorld 代码，LaRes 未作修改。
"""

import os

# 两个版本分别使用各自的资产目录（LaRes 用 v2 任务，故实际走 assets_v2）
ENV_ASSET_DIR_V1 = os.path.join(os.path.dirname(__file__), "assets_v1")
ENV_ASSET_DIR_V2 = os.path.join(os.path.dirname(__file__), "assets_v2")


def full_v1_path_for(file_name):
    """返回 assets_v1 下的资源绝对路径。"""
    return os.path.join(ENV_ASSET_DIR_V1, file_name)


def full_v2_path_for(file_name):
    """返回 assets_v2 下的资源绝对路径。"""
    return os.path.join(ENV_ASSET_DIR_V2, file_name)