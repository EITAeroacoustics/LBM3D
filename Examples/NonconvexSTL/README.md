# NonconvexSTL

四层全周期凹角。body.stl 采用 T71 同一闭合 L 形实体，layout.txt 指定每层块，用于多次反射短程检查。

按[单卡运行说明](../README.md#单卡运行)复制整个目录并进入副本。将安装目录下的 `bin` 加入 `PATH`，依次运行 `exaflow_preprocess --config preprocess.inputs`、`exaflow --config run.inputs`。每步先用 `--check-config` 预检对应文件。核对 `center.xdmf` 和 `surface.xdmf`。
