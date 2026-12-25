# RefinedSphere3D

四层固定球体。物理坐标包围盒分别覆盖壁面与尾流，六个面各启用两格缓冲。来流 0.02，尾流扰动 0.001。几何来自 body.stl，球心和半径仅指定扰动位置与尺度。

本模板用普通反射验证六面缓冲。正系数 Smagorinsky 与 Type II 海绵互斥，不能直接在这个包上启用曲壁 WMLES。若要使用[固定曲壁模型](../InputNames.md#固定曲壁-wmles)，须先为无海绵工况重新前处理。

x 低面为速度入口，高面为密度出口。z 两面为开放远场。y 低面为理想自由滑移，高面为对称面，两者均使用镜面反射。缓冲只作用于 L0 碰撞，镜面法向参考速度为零。32³ 网格去掉 28³ 内区后共有 10816 个缓冲格点，棱角处按覆盖面限幅。

L1 为外围，L2 由近场和尾流两个区域合并，L3 覆盖球面和反射支撑。该小球没有可整块移除的内部区域，预检显示 removed_blocks=0 属正常情况。需要保存分块时加入 `refinement.layout_output = actual.txt`。

按[单卡运行说明](../README.md#单卡运行)复制整个目录并进入副本。将安装目录下的 `bin` 加入 `PATH`，依次运行 `exaflow_preprocess --config preprocess.inputs`、`exaflow --config run.inputs`。每步先用 `--check-config` 预检对应文件。核对 `center.xdmf` 和 `surface.xdmf`。
