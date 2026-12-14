# D96 六面缓冲与长方体加密 · Re=250

四卡完成 6,000 粗步、96,000 最细层步，t*=100。逐粗步记录载荷，统计 t*=75–100（含两端，1,501 点）。沿用来流速度 0.1、ν=0.0048、D=12、球心 (96,96,96)、初始横向扰动幅值 0.01、五次细分的相同二进制 STL。V18 EB2 每轴子格数 4，三阶平衡态、FP32 偏差存储。x 速度入口、密度出口，y/z 开放远场。六面各 12 个 L0 格，最大强度 0.15，覆盖 898,560 格。

| 配置 | 平均 CD | 平均横向升力向量的模 | σ(CD) | σ(CLy) |
| --- | ---: | ---: | ---: | ---: |
| 原周期侧面、双端缓冲、薄壳 | 0.726009 | 0.059760 | 0.000552 | 0.000320 |
| 开放侧面、六面缓冲、长方体 | 0.710783 | 0.061757 | 0.00000198 | 0.00000644 |

以项目固定参考值 0.701、0.059 为基准，阻力偏高 1.40%，升力偏高 4.67%。本次同时改动侧面、吸收区域、加密布局以及初始扰动的离散采样，无法分离单项影响。统计时段早于冻结的 Re=250 验收窗口，仅作诊断。末态迎风区 α≥0.01 的负切向速度体积分数为零，α<0.01 的 1,720 格最低密度 0.991360、最小切向速度 0.012147 U∞。

## 加密区域

物理区间左闭右开。球体包围盒在三轴采用相同区间，尾流盒在下游与它相接。L0 为 192×96×96，格宽 2。逐层 2:1 嵌套，按最大边长 32 切块，子层保留两父格保护距离。

| 层 | 格宽 | 球体盒各轴 | 尾流 x | 尾流 y 和 z | 块数 |
| --- | ---: | --- | --- | --- | ---: |
| L1 | 1 | [72,120) | [120,240) | [80,112) | 12 |
| L2 | 0.5 | [80,112) | [112,180) | [84,108) | 28 |
| L3 | 0.25 | [84,108) | [108,132) | [88,104) | 39 |
| L4 | 0.125 | [88,104) | 无延伸 | 无延伸 | 64 |

前处理四个 rank 各 16 个最细块、10,814 个切格、602,148 条路径。求解器按运行分区重读。T34 的 0／1／2／10 步 × 1／2／4 rank 逐位检查均通过；有缓冲时单独的 x 面收支账本不可用。生产求解和前处理关闭测试钩子，T34 验证构建开启。AMReX 26.11 分用 CPU MPI/OpenMP EB 和 CUDA MPI 两套安装。未评价扩展性能。

## 复现

在项目根目录设置 CPU、GPU、CHECK 三个构建目录，out 指向新的绝对路径。

```sh
set -e
b="$PWD/Benchmarks/RefinedSphere3D"
out="$PWD/runs/replay_d96_box"
python3 "$b/generate_d96_box_wake.py" "$out"
OMP_NUM_THREADS=4 mpirun --bind-to none -np 4 "$CPU/lbm3d_preprocess" "$out/inputs"
python3 "$b/T34_sparse_sphere_bits.py" "$CHECK/lbm3d_refined_surfel_contract" "$out/inputs" "$out/bits" --reviewed-layout "$out/refinement_layout.txt"
python3 "$b/T36_near_wall.py" prepare "$out/package" "$out/points.csv" "$out/meta.json" --cell-width 0.125
python3 "$b/T35_re250_sparse.py" "$GPU/lbm3d" "$out/inputs" "$out/vis100" --ranks 4 --steps 6000 --metrics-interval 60 --load-interval 1 --window-start-tstar 75 --window-end-tstar 100 --sample-points-input "$out/points.csv" --export-center-plane --export-surfel-density
python3 "$b/T36_near_wall.py" analyze "$out/meta.json" "$out/vis100/result.json" "$out/vis100/sample_points_output.csv" "$out/vis100/near.json"
```

ParaView 实际读取两个截面（各 54,816 单元），center_z_actual_grid.vtk 为 x-y，center_y_actual_grid.vtk 为 x-z。球心法向坐标为 96，采样格心为 96.0625。surface.pvtp 依赖四个分片，合并后的 sphere_rho.vtp 可单独读取。共 694,472 个多边形、694,422 个唯一顶点，密度 0.991216–1.015867，原始与合并文件各顶点数据逐值一致，未发现开边或非流形边。PNG 截面图展示局部，使用球心相对坐标并按 D 归一，球内用白色圆盘遮罩。输入和日志保留工作站路径，重算请重新生成。
