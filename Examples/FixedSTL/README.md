# FixedSTL

本目录包含同一固定物体的两个工况，任选一个。两者共用 `body.stl` 与 `run.inputs`，均不需要球体参数。示例几何为半径 0.75、中心 (16,16,16) 的球面。

- [external.inputs](external.inputs) 适用于外流。x 低端速度入口、高端密度出口，y/z 成对远场，三层命名区域叠加基础层。替换 STL 后检查坐标、加密支撑和截面位置。
- [preprocess.inputs](preprocess.inputs) 用于复现四层全周期网格，由 `layout.txt` 固定各层分块。

斜向来流可在 `external.inputs` 中设 `boundary.x_min.velocity = 0.02 0.004 -0.002`。同时将 `boundary.y_min.velocity`、`boundary.y_max.velocity`、`boundary.z_min.velocity` 和 `boundary.z_max.velocity` 改为相同的全局速度。设 `initial.velocity = 0 0 0` 可从静止场起算。更改后请在新目录重新前处理。

随附的 `run.inputs` 默认使用普通反射。若要研究固定加密单体的壁面剪切，先核对[曲壁 WMLES 的适用条件和配置](../InputNames.md#固定曲壁-wmles)。`surface.output` 写出质心密度，`wall.output` 另写曲壁诊断。

两个工况都使用 V24。请保留 `EbWork` 和全部档案。旧版固定 STL 包需重新前处理。若要检查各层负载与内存，在 `run.inputs` 加入 `log.resource_usage = 1`，参见[资源统计](../InputNames.md#资源统计前处理和求解均可选)。

两个工况分别使用新目录。下面以外流为例。复现全周期工况时将前处理文件名换为 `preprocess.inputs`。

复制整个目录到新的可写目录，进入该副本。以下命令使用一个 GPU，安装根目录由 EXAFLOW_ROOT 指定。

```sh
p="$EXAFLOW_ROOT/bin/exaflow_preprocess"
s="$EXAFLOW_ROOT/bin/exaflow"
"$p" --check-config external.inputs
"$p" --config external.inputs
"$s" --check-config run.inputs
"$s" --config run.inputs
```

终步用 ParaView 打开 center.xdmf 和 surface.xdmf，对应流场格心数据和表面面元质心密度。这些短程输入用于程序验证，物理结论需独立验收。
