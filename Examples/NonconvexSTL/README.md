# NonconvexSTL

四层全周期凹角。body.stl 采用 T71 同一闭合 L 形实体，layout.txt 指定每层块，用于多次反射短程检查。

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
