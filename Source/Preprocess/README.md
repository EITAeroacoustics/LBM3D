# 前处理程序

`lbm3d_preprocess` 用三维 MPI/OpenMP、双精度的 CPU AMReX 构建。它把案例定义转换成可由求解器分布式读取的**初值案例包**；前处理和求解器使用各自匹配的 AMReX 构建及独立的构建目录。

## 功能与职责边界

| 环节 | 前处理负责 | 求解器负责 |
| --- | --- | --- |
| 网格 | 建立 L0 网格块与固定 2:1 加密层级；可读取稀疏矩形布局 | 按本次 rank 和设备选择块映射，按包内几何推进 |
| 初态 | 案例通过 `PreprocessCase::initial_condition` 填入密度和三维速度；逐层并行写出四分量 `InitialMacros` | 由宏观初态生成 D3Q19 平衡分布函数并编码 AA 存储 |
| 物理设置 | 保存逐面边界条件、可选均匀体积力、稀疏缓冲强度和 `dimensionless` 单位约定 | 实施边界、Guo 力项和数值推进；从运行输入读取 `physics.nu` |
| 固定几何 | 在本 rank 所属块内裁剪球面三角形，写入 Surfel、流体格体积／质心及反射输运计划 | 在时间步内执行 Surfel 修正和 AA 槽写回 |
| 运行控制 | 不保存停止条件或诊断选项 | `Driver` 控制步数和停止条件；求解器入口按需执行诊断 |

`preprocess.cpp` 选择案例并组织写包；`PreprocessGrid.*` 构造网格；`InitialMacroWriter.H` 约束初态填写；`SurfelGeometry.*`、`SurfelGeneration.*`、`SurfelFluidCells.*` 和 `SurfelPlan.*` 生成静态几何；`ReflectedTransportWriter.*` 生成 V13/V14 的反射输运记录；`CaseIO/` 负责包格式与并行 I/O。宏观初态路径不使用 D3Q19；只有 Surfel 静态输运计划及其包校验使用 `Model/D3Q19.H` 中的方向定义。前处理不链接数值核心，也不解释 AA 奇偶存储或碰撞后的分布函数。

内置 `case.kind=uniform` 始终可用。默认构建还包含开发案例 `tgv`、`square_duct` 和 `sphere_static`；设置 `LBM_BUILD_BENCHMARK_CASES=OFF` 时只编入均匀场。新案例应提供 `PreprocessCase`，按当前应用入口接入，不修改 LBM3D 数值核心。

## 数据流与并行方式

1. 无稀疏布局时，AMReX 根据输入构建 L0 网格块；指定 `refinement.layout_file` 时，文件中的 L0 块为准，前处理只检查其无重叠且完整覆盖基础域，再为这些块建立本次 rank 映射。`refinement.n_levels` 和逐层矩形区域定义固定加密。
2. MPI rank 只生成并写入自己拥有的网格块；初始宏观场由 rank 内 OpenMP 线程填充，通过 AMReX `VisMF` 按层并行写出并释放暂存场。
3. 有球面时，前处理先按曲面包围盒跳过不相交块的几何计算，再生成静态 Surfel、流体格记录和 V13/V14 反射目标计划；空块仍写入空记录。MPI 只路由需要跨 rank 归属的静态记录。
4. 各层数据和 `Header` 写完后才发布 `Complete`。求解器可使用不同的 rank 数重新映射并分布式读取，初值从第 0 步开始。

当前球面回调仍在**每个 rank 构造完整闭合三角网**，但每次运行只构造、校验一次，所有层级共用这份物理几何；流体体积矩要求凸体。网格块的分布式写入不等于几何的分布式读取。复杂外部曲面、精确 Restart 和球体 Re=250／100／300 物理验收尚未完成。案例包中的四分量宏观场是初值，不是求解结果，也不足以精确恢复运行中的分布函数状态。

## 构建与运行

先安装三维、MPI、OpenMP、DOUBLE 的 CPU AMReX，再在项目根目录运行：

```sh
cmake -S . -B build-preprocess-cpu -DCMAKE_BUILD_TYPE=Release \
  -DAMReX_DIR=/path/to/cpu-amrex/lib/cmake/AMReX -DLBM_PREPROCESS_ONLY=ON
cmake --build build-preprocess-cpu --target lbm3d_preprocess -j
```

例如生成 TGV 初值包，再用单独构建的求解器运行：

```sh
OMP_NUM_THREADS=4 mpiexec -n 2 build-preprocess-cpu/lbm3d_preprocess \
  Benchmarks/TGV3D/inputs_smoke_64 case.kind=tgv package.path=/shared/tgv-case
mpiexec -n 4 build/lbm3d/lbm3d \
  package.path=/shared/tgv-case physics.nu=0.06 max_step=100
```

前处理输入需要 `package.path`、`case.kind`，以及 AMReX 的 `geometry.prob_lo/hi`、`geometry.is_periodic`、`amr.n_cell`；当前入口要求 `amr.max_level=0`，更细层由 `refinement.*` 定义。案例边界须与几何周期性一致。`package.path` 必须位于所有参与计算的节点可访问的文件系统。上述 TGV 输入文件还含有求解器运行参数；前处理不会把其中的黏度或步数写入案例包。运行时按每个 rank 分配的物理核心数设置 `OMP_NUM_THREADS` 并绑定线程。

常用的前处理选项：

| 选项 | 作用 |
| --- | --- |
| `package.save_mapping=1` | 保存前处理推荐映射；求解器可按实际 rank 数重新分区 |
| `package.vismf_noutfiles=N` | 限制各层 `VisMF` 并发数据文件数；不写入包头 |
| `package.surfel_write_threads=N` | 设置每 rank 的 Surfel 文件写线程数，默认最多 4；不改变数值记录 |
| `refinement.n_levels=N`、`refinement.layout_file=...` | 定义固定层数及稀疏矩形布局；无布局文件时逐层设置 `refinement.levelN.coarse_lo/hi` |
| `surfel.*_fraction` | 调整几何容差；缺省值与允许范围由程序校验并在日志中输出 |

均匀场的 y/z 可设置 `case.boundary_y/z=far_field`，并将相应 `geometry.is_periodic` 分量设为 0；球体使用 `sphere.side_far_field=1` 同时开放 y/z 四面，x 仍按 `sphere.inlet_outlet` 定义。远场参考速度取案例初始速度，参考密度取 `outlet_rho` 或 `sphere.outlet_density`。

静态 Type II 缓冲区按计算域六个外边界面定义。每个面的 `thickness_cells` 为 L0 格数，缺省或为 0 时关闭；启用时 `maximum_strength` 缺省为 0.5。例如：

```text
sponge.x_min.thickness_cells = 8
sponge.x_min.maximum_strength = 0.15
sponge.x_max.thickness_cells = 8
sponge.x_max.maximum_strength = 0.20
sponge.y_min.thickness_cells = 4
sponge.y_max.thickness_cells = 4
sponge.z_min.thickness_cells = 4
sponge.z_max.thickness_cells = 4
```

`x_min` 须对应速度入口、`x_max` 须对应压力出口；y/z 面须对应开放远场边界。每个面覆盖整个横截面，局部强度从缓冲内缘向域外边界按二次剖面增加。重叠格点采用 `min(sqrt(sum(beta_face^2)), max(beta_max,face))`，式中最大值只取覆盖该格点的面；对面厚度之和须小于该轴 L0 长度。所有面共用入口速度和出口密度给出的远场参考态。启用时须将旧式 `case.sponge_width_cells` 或球体 `sphere.*sponge_width_cells` 置 0；分层案例的缓冲区还须与首个细层 patch 隔至少一个 L0 格点。前处理按网格块写 V17 `SpongeStrength` 稀疏场；求解器按本次 rank 映射读取，运行时不再计算区域叠加。V16 的全局封顶语义不同，当前求解器要求重新生成 V17 包。

均匀场可设置 `case.rho/ux/uy/uz`、`case.force_x/y/z` 和逐轴 `case.boundary_x/y/z`；默认密度为 1、速度与力为 0、三轴周期。球体布局与专项输入见[分层球体案例](../../Benchmarks/RefinedSphere3D/README.md)，包版本和求解器诊断见[总体说明](../README.md)。

多节点测量使用[T60_preprocess_multinode.py](../../Benchmarks/RefinedSphere3D/T60_preprocess_multinode.py)。当前脚本使用 Open MPI 的 rank 环境变量和 GNU `/usr/bin/time`。它先检查各节点能访问可执行程序、输入、布局和共享输出目录，再记录各 rank 的用时及峰值内存；其输出目录须预先不存在。示例：

```sh
python3 Benchmarks/RefinedSphere3D/T60_preprocess_multinode.py \
  /shared/bin/lbm3d_preprocess /shared/cases/sphere/inputs \
  /shared/results/preprocess_d192_2nodes \
  --ranks 8 --threads-per-rank 7 --min-hosts 2 \
  --mpirun-args='--map-by ppr:4:node:PE=7 --bind-to core'
```

前处理相关验证包括案例包分布式读写 `T15_case_package.py`、V13/V14 球体包 `T33_sparse_sphere.py`，以及源码树外的[安装包消费者](../../Tests/PackageConsumer/CMakeLists.txt)；各测试按其说明选择前处理和求解器构建。
