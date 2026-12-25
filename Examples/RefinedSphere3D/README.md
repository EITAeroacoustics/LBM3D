# RefinedSphere3D

四层固定球体。物理坐标包围盒分别覆盖壁面与尾流，六个面各启用两格缓冲。来流 0.02，尾流扰动 0.001。几何来自 body.stl，球心和半径仅指定扰动位置与尺度。

本模板用普通反射验证六面缓冲。正系数 Smagorinsky 与 Type II 海绵互斥，不能直接在这个包上启用曲壁 WMLES。若要使用[固定曲壁模型](../InputNames.md#固定曲壁-wmles)，须先为无海绵工况重新前处理。

x 低面为速度入口，高面为密度出口。z 两面为开放远场。y 低面为理想自由滑移，高面为对称面，两者均使用镜面反射。缓冲只作用于 L0 碰撞，镜面法向参考速度为零。32³ 网格去掉 28³ 内区后共有 10816 个缓冲格点，棱角处按覆盖面限幅。

L1 为外围，L2 由近场和尾流两个区域合并，L3 覆盖球面和反射支撑。该小球没有可整块移除的内部区域，预检显示 removed_blocks=0 属正常情况。需要保存分块时加入 `refinement.layout_output = actual.txt`。

复制整个目录到新的可写目录，进入该副本。以下命令使用一个 GPU，安装根目录由 EXAFLOW_ROOT 指定。

```sh
p="$EXAFLOW_ROOT/bin/exaflow_preprocess"
s="$EXAFLOW_ROOT/bin/exaflow"
"$p" --check-config preprocess.inputs
"$p" --config preprocess.inputs
"$s" --check-config run.inputs
"$s" --config run.inputs
```

终步用 ParaView 打开 center.xdmf 和 surface.xdmf，对应流场格心数据和表面面元质心密度。 这些短程输入用于程序验证，物理结论需独立验收。
