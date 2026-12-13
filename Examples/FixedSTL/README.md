# FixedSTL

四层全周期球体。body.stl 是半径 0.75、中心 (16,16,16) 的三角面网格。layout.txt 固定每层块，未启用扰动。

复制整个目录到新的可写目录，进入该副本。以下命令使用一个 GPU，安装根目录由 LBM_ROOT 指定。

```sh
p="$LBM_ROOT/bin/lbm3d_preprocess"
s="$LBM_ROOT/bin/lbm3d"
"$p" --check-config preprocess.inputs
"$p" --config preprocess.inputs
"$s" --check-config run.inputs
"$s" --config run.inputs
```

终步用 ParaView 打开 center.xdmf 和 surface.xdmf，对应流场格心数据和表面顶点密度。 这些短程输入用于程序验证，物理结论需独立验收。
