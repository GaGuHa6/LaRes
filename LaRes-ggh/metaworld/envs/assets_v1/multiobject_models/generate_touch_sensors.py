"""
【MetaWorld 资产生成脚本：为一个球形物体生成 20 个"触摸传感器"的 XML 片段】

这是 MetaWorld 建模时用的一次性工具，**不参与 LaRes 训练**，也不会被 import。

用途：
    在 MuJoCo 里，要让物体表面能被"摸到"，需要在其 body 上铺一圈
    site（传感器贴片）+ touch（触摸传感器）。本脚本沿球体赤道均匀
    摆放 num_sensors 个椭球形 site，并各自挂一个 touch 传感器，
    最后把生成的 XML 片段写进 touchsensor.xml。

产物形式（需要手工粘进对应的 <body> 里）：
    <site name="sensorsurf0" pos="0.05 0.0 0" size="0.008 ..." type="ellipsoid"/>
    <touch name="touchsensor0" site="sensorsurf0"/>
    ...

⚠️ 本文件属于内嵌的第三方 MetaWorld 代码，LaRes 未改动其实现。
"""
import xml.dom.minidom as minidom
import xml.etree.ElementTree as ET

import numpy as np

# 传感器数量与相邻角度步长（均分一圈 360°）
num_sensors = 20
angle_shift = np.pi * 2 / num_sensors

# 根节点：名字提示"这段内容要插进物体 body 内部"
root = ET.Element("to_be_inserted_into_particle_body")

ball_radius = 0.05

# 贴片的等效半径：按赤道周长均分，再取一半（保证相邻贴片刚好相接）
circum = 2 * np.pi * ball_radius
srad = circum / num_sensors / 2
srad = round(srad, 3)

# 沿赤道放置 site
for i in range(num_sensors):
    angle = i * angle_shift
    x = round(np.cos(angle) * ball_radius, 4)
    y = round(np.sin(angle) * ball_radius, 4)
    # body = ET.SubElement(root, "body", name="sensbody" + str(i), pos="0 0 0", euler="0 0 " + str(angle))
    ET.SubElement(
        root,
        "site",
        name="sensorsurf" + str(i),
        pos=str(x) + " " + str(y) + " 0",
        size=str(srad) + " " + str(srad) + " " + str(srad),
        type="ellipsoid",
        rgba="0.3 0.2 0.1 1",
    )


# 为每个 site 挂一个 touch 传感器
for i in range(num_sensors):
    body = ET.SubElement(
        root, "touch", name="touchsensor" + str(i), site="sensorsurf" + str(i)
    )

tree = ET.ElementTree(root)


# 输出为带缩进的可读 XML
xml_str = minidom.parseString(ET.tostring(tree.getroot(), "utf-8")).toprettyxml(
    indent="    "
)


f = open("touchsensor.xml", "wb")
f.write(xml_str)
f.close()


# tree.write("filename.xml")