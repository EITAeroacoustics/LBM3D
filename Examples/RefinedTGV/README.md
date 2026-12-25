# RefinedTGV

两层全周期 TGV。center 区域的物理范围为 [8,24)³，对应父层各轴索引 8～23。L1 间距为 0.5。

按[单卡运行说明](../README.md#单卡运行)复制整个目录并进入副本。将安装目录下的 `bin` 加入 `PATH`，依次运行 `exaflow_preprocess --config preprocess.inputs`、`exaflow --config run.inputs`。每步先用 `--check-config` 预检对应文件。核对 `center.xdmf`。
