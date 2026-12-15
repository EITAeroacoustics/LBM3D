# RefinedTGV

两层全周期 TGV。center 区域的物理范围为 [8,24)³，对应父层各轴索引 8～23。L1 间距为 0.5。

复制整个目录到新的可写目录，进入该副本。以下命令使用一个 GPU，安装根目录由 EXAFLOW_ROOT 指定。

```sh
p="$EXAFLOW_ROOT/bin/exaflow_preprocess"
s="$EXAFLOW_ROOT/bin/exaflow"
"$p" --check-config preprocess.inputs
"$p" --config preprocess.inputs
"$s" --check-config run.inputs
"$s" --config run.inputs
```

终步用 ParaView 打开 center.xdmf。 这些短程输入用于程序验证，物理结论需独立验收。
