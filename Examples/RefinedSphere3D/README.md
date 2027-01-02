# RefinedSphere3D

四层固定球体。物理坐标包围盒分别覆盖壁面与尾流，六个面各启用两格缓冲。来流 0.02，尾流扰动 0.001。几何来自 body.stl，球心和半径仅指定扰动位置与尺度。

模板默认普通反射。用同一 V25 包测试六面缓冲与[曲壁模型](../InputNames.md#固定曲壁-wmles)时，可以在 `run.inputs` 末尾追加以下配置。请在独立输出目录从初始场运行，勿混用旧断点。两步模板只用于验证配置和推进。

```text
turbulence.model = smagorinsky
turbulence.cs = 0.1
wall.model = eb_wmles
wall.law = pge
```

x 低面为速度入口，高面为密度出口。z 两面为开放远场。y 低面为理想自由滑移，高面为对称面，两者均使用镜面反射。缓冲只作用于 L0 碰撞，镜面法向参考速度为零。32³ 网格去掉 28³ 内区后共有 10816 个缓冲格点，棱角处按覆盖面限幅。

L1 为外围，L2 由近场和尾流两个区域合并，L3 覆盖球面和反射支撑。默认保留球内分块。仅显式开启粗化时预检才报告移除量，该小球没有可整块移除的内部区域，因此显示 `removed_blocks=0`。需要保存分块时加入 `refinement.layout_output = actual.txt`。

按[单卡运行说明](../README.md#单卡运行)复制整个目录并进入副本。将安装目录下的 `bin` 加入 `PATH`，依次运行 `exaflow_preprocess --config preprocess.inputs`、`exaflow --config run.inputs`。每步先用 `--check-config` 预检对应文件。核对 `center.xdmf` 和 `surface.xdmf`。
