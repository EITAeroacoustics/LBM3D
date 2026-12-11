# 前处理程序

`lbm3d_preprocess` 用三维 MPI/OpenMP、双精度的 CPU AMReX 构建。它把案例定义转换成可由求解器分布式读取的**初值案例包**；前处理和求解器使用各自匹配的 AMReX 构建及独立的构建目录。

## 功能与职责边界

| 环节 | 前处理负责 | 求解器负责 |
| --- | --- | --- |
| 网格 | 建立 L0 网格块与固定 2:1 加密层级；可读取稀疏矩形布局，不保存前处理 rank 归属 | 按本次 MPI rank 数由 AMReX 分配块，按包内几何推进 |
| 初态 | 案例通过 `PreprocessCase::initial_condition` 填入密度和三维速度；逐层并行写出四分量 `InitialMacros` | 由宏观初态生成 D3Q19 平衡分布函数并编码 AA 存储 |
| 物理设置 | 保存逐面边界条件、可选均匀体积力、稀疏缓冲强度和 `dimensionless` 单位约定 | 实施边界、Guo 力项和数值推进；从运行输入读取 `physics.nu` |
| 固定几何 | 读取 STL 三角面，在本 rank 所属块内裁剪，写入 Surfel、流体格体积／质心及反射输运计划 | 在时间步内执行 Surfel 修正和 AA 槽写回 |
| 运行控制 | 不保存停止条件或诊断选项 | `Driver` 控制步数和停止条件；求解器入口按需执行诊断 |

`preprocess.cpp` 选择案例、读取 `surface.stl_file` 参数并组织写包；`PreprocessGrid.*` 构造网格；`InitialMacroWriter.H` 约束初态填写。`SurfacePreparation.*` 将 STL 分片、逐层几何和块归属组装为可供后续生成使用的局部曲面；`StlSurface.*` 分片读取曲面，`DistributedSurfaceValidation.*` 校验几何并计算全局包围盒，`SurfaceRouting.*` 依照网格块归属路由三角面。`SurfelGeometry.*`、`SurfelGeneration.*`、`SurfelFluidCells.*` 和 `SurfelPlan.*` 生成静态几何；`ReflectedTransportWriter.*` 生成 V13/V15/V17 的反射输运记录；`CaseIO/` 负责包格式与并行 I/O。STL 文件选择独立于 `case.kind`；案例通过 `PreprocessCase` 声明是否要求 STL，以及可选的面数预期。宏观初态路径不使用 D3Q19；只有 Surfel 静态输运计划及其包校验使用 `Model/D3Q19.H` 中的方向定义。前处理不链接数值核心，也不解释 AA 奇偶存储或碰撞后的分布函数。

内置 `case.kind=uniform` 始终可用。默认构建还包含开发案例 `tgv`、`square_duct` 和 `sphere_static`；设置 `LBM_BUILD_BENCHMARK_CASES=OFF` 时只编入均匀场。新案例应提供 `PreprocessCase`，按当前应用入口接入，不修改 LBM3D 数值核心。

闭合凸体几何可配合 `uniform` 或 `sphere_static` 初态案例使用；`sphere_static` 要求提供 STL。需同时配置稀疏分层布局，例如在现有输入中加入：

```text
case.kind = sphere_static
surface.stl_file = /shared/cases/body.stl
```

STL 顶点须直接使用本案例的无量纲物理坐标。`sphere.radius` 与 `sphere.center_x/y/z` 只用于可选的尾流初态扰动；`sphere.subdivisions` 是球体回归脚本的可选面数核对参数，不负责生成几何。

## 数据流与并行方式

1. 无稀疏布局时，AMReX 根据输入构建 L0 网格块；指定 `refinement.layout_file` 时，文件中的 L0 块为准，前处理检查其无重叠且完整覆盖基础域，再为并行写入临时分配本次 rank。`refinement.n_levels` 和逐层矩形区域定义固定加密。
2. MPI rank 只生成并写入自己拥有的网格块；初始宏观场由 rank 内 OpenMP 线程填充，通过 AMReX `VisMF` 按层并行写出并释放暂存场。
3. 有 STL 曲面时，前处理先按曲面包围盒跳过不相交块的几何计算，再生成静态 Surfel、流体格记录和 V13/V15/V17 反射目标计划；空块仍写入空记录。MPI 只路由需要跨 rank 归属的静态记录。
4. 各层数据和 `Header` 写完后才发布 `Complete`。求解器可使用不同的 rank 数重新映射并分布式读取，初值从第 0 步开始。

求解器按本次 MPI 作业中的 rank 数调用 AMReX `DistributionMapping`；MPI 启动配置决定每个节点启用多少 rank/GPU。当前映射按同等 rank 容量工作，不按异构 GPU 的显存或算力设置权重。

`sphere_static` 必须提供 `surface.stl_file`，可读 ASCII 和二进制 STL。多 rank 时，二进制 STL 以 MPI-IO 按固定 50 字节面片记录分片读取；ASCII STL 每个 rank 流式扫描文件，但只保留分配给自己的面片，因而不复制整份几何到内存，读盘量仍随 rank 数增加。超大模型建议使用二进制 STL。面片 ID 始终取 STL 中的记录序号，与前处理 rank 数无关。坐标直接使用案例的无量纲物理坐标，不自动缩放或平移；标准二进制 STL 的顶点精度为 FP32，ASCII 顶点按文本数值解析。顶点顺序决定外法向，文件中的 facet normal 不参与计算。输入须为闭合、外向、单连通的凸体三角网，且离各域面至少一个 L0 格宽。二进制 STL 的相邻面凸性检查默认允许一个 `FP32 epsilon × 局部坐标量级` 的顶点舍入余量；可用 `surfel.binary_convexity_roundoff_factor` 调整，设为 0 则执行严格检查。ASCII STL 不使用该余量，明显非凸的二进制网格仍会被拒绝。非凸体、多部件和开放曲面会在前处理阶段拒绝；一般非凸几何的体积分割尚未实现。精确 Restart 和球体 Re=250／100／300 物理验收尚未完成。案例包中的四分量宏观场是初值，不是求解结果，也不足以精确恢复运行中的分布函数状态。

`Tests/IBM/surfel_closed_volume.cpp` 中的非凸体积积分仅是研究性契约，不属于前处理生产接口。`ValidateDistributedClosedSurface` 当前仅是测试用基础门槛；它检查分布式面片邻接连通性、无共享顶点面片的接触，以及相邻面超出共享边／点的重叠；尚未接入生产切格路径。非凸实施和验收范围见[实施任务](../../LBM3D实施任务.md#p2-ibm-nonconvex静态非凸几何实施计划进行中)。

`NonconvexVoxelMoment` 是局部切格体积的研究性实现：对与格子相交的面片裁剪，并用上 x 格面轮廓积分补齐闭合边界，直接计算固体／流体体积和质心。它要求调用者提供一致的固体内外判定；目前只有解析 L／U 形测试提供该判定，尚无分布式生产实现，因此不参与案例包生成。

`DistributedSolidPointLocation` 提供研究性的批量 MPI 点内外判定：三角面按 y/z 投影分箱，各查询只发给对应分箱的负责 rank，用沿 x 射线的交点奇偶数判定。落在面片或投影边上的点明确拒绝，避免静默归类。`NonconvexVoxelCapQueries` 可先收集多个格子的所需点并做一次 MPI 分类；L 形研究测试已将分类结果送回局部体积积分，但生产前处理尚未完成网格块查询批处理与流体连通性拒绝。

`NonconvexVoxelPartition` 是另一个研究性切格契约：它用实际穿过格子的三角面所在平面将格子分成凸子格，通过子格代表点的批量内外判定计算体积和连通图。相邻流体子格必须共享非零面积格面；出现多片流体时明确拒绝并建议加密。该方法可能比轮廓积分昂贵，尚未在真实 D192 表面格子上测量分割规模和耗时，因此不用于生产案例包。

`lbm3d_nonconvex_routed_voxels_contract` 把真实二进制 L 形 STL 的分片读取、闭合校验、AMReX 块路由、局部切格与批量 MPI 点定位串起，在 1／2／3／4 rank 检查 16 格的解析体积和一阶矩；偏移凹角源格还检查第一命中体积 0.25。现对这 16 格的 18 个 D3Q19 方向逐面检查源支撑不超过流体体积，且九格反射目标的体积和一阶矩逐面闭合。它仍是独立测试目标；生产 `lbm3d_preprocess` 仍只接受凸体。

`BuildNonconvexFluidBoxData` 按拥有的网格块流式生成非全流体格记录，在固定大小的批次内构造局部凸子格、批量调用 MPI 点定位，再归并流体体积和质心；无需在 rank 保存所有待处理子格。细网格 L 形测试超过一个批次，逐格对照解析体积／一阶矩，并验证 1／2 OpenMP 工作者结果逐位一致、被子层覆盖的格子不写记录。该函数尚未接入生产案例包，真实大网格的峰值内存和耗时仍待测量。

用 `python3 Tests/Preprocess/T68_nonconvex_routed_links.py <CPU构建目录>/lbm3d_nonconvex_routed_voxels_contract` 在工作站生成临时 L 形 STL，并比较 1／2／3／4 rank 的逐格逐方向源支撑及合并后 V13 输运计划的位级签名；脚本结束后删除临时 STL。

`BuildNonconvexSourceFragments` 从一个流体源格、完整一步邻域面片和已分类的流体子区生成第一命中 V13 片段，再交给现有 `MergeTransportSourceFragments` 合并。L 形 16 个偏移源格均通过合并器的体积、目标路由及唯一记录检查；这还不是生产案例包写入，也未证明曲面大网格上的目标覆盖。

`BuildRoutedClosedSurface` 是非凸研究路径的几何入口：只把局部网格需要的面片路由到 rank，不使用凸体的全局支撑平面。已有 `RoutedSurface` 容器可承载这两类已路由数据；生产入口仍显式调用凸体校验。非凸反射计划必须先解决凹角遮挡，不能将该研究入口直接接到写包流程。

`FirstSurfaceHit` 是首交界的点式研究判据：对穿越局部面片的线段按命中时间选第一个面，并区分进入／离开固体。它只接受横穿三角面的非退化交点；生产反射计划仍需对整个源格的首交界支撑做体积和一阶矩积分。

`BuildFirstHitSupportPieces` 研究路径将源格的凸流体子区与候选面片扫掠体相交，并减去更早命中的面片区域；`FirstHitSupportMoments` 和 `FirstHitReflectedTargetMoments` 对这些区域积分体积、一阶矩和中心二阶矩。`BuildFirstHitTargetRoutes` 按 D3Q19 的至多九个目标格枚举反射路由。解析 L／U 形及交叉平面已检查首交界支撑和目标分割后的矩闭合。候选面片的跨块完备性、实际分布式网格上的目标路由、V13 写包和求解器验收仍未完成，生产包继续使用已验收的凸体输运路径。

分布式校验将边与顶点按坐标哈希分配给负责 rank，检查闭合、面朝向、局部凸性、连通性和正体积，不在根 rank 汇集整份网格。`RouteSurfaceTriangles` 按三角面包围盒分发 Surfel 所需面片；`RouteInfluentialPlanes` 按支撑平面与网格块的关系分发切格体积所需约束。被子层完整覆盖的父层块不接收面片或支撑平面。两类记录合并去重并按面片 ID 排序。rank 常驻几何量随本地网格需要的面片和支撑平面增长；若一个 rank 拥有覆盖整个物体的大块，或其多个块分布在物体的不同方向，仍可能需要完整几何。前处理日志报告原始总面数和最大 rank 路由后面数；该值在 D48 两 rank 回归中等于总面数 8192，说明此布局未降低最大 rank 的几何常驻量。

Surfel 与反射输运生成按实际网格块索引候选三角面，避免每块扫描本 rank 的所有面片；`SurfaceTriangleIndex` 只为请求的本地块保存候选表，不按全局块数建立空表。切格体积只保留可影响本地块的支撑平面，按面片 ID 顺序裁剪。分布式输入和几何计算的数值检查见 `lbm3d_stl_shard_contract`、`lbm3d_distributed_surface_validation_contract`、`lbm3d_surface_routing_contract` 和 `T58_fluid_routing.py`。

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
| `package.vismf_noutfiles=N` | 限制各层 `VisMF` 并发数据文件数；不写入包头 |
| `package.surfel_write_threads=N` | 设置每 rank 的 Surfel 文件写线程数，默认最多 4；不改变数值记录 |
| `refinement.n_levels=N`、`refinement.layout_file=...` | 定义固定层数及稀疏矩形布局；无布局文件时逐层设置 `refinement.levelN.coarse_lo/hi` |
| `surfel.*_fraction` | 调整几何容差；缺省值与允许范围由程序校验并在日志中输出 |
| `surfel.binary_convexity_roundoff_factor` | 二进制 STL 顶点 FP32 舍入的凸性余量系数，默认 1，允许 0–4；ASCII STL 不使用 |

均匀场的 y/z 可设置 `case.boundary_y/z=far_field`，并将相应 `geometry.is_periodic` 分量设为 0；球体使用 `sphere.side_far_field=1` 同时开放 y/z 四面，x 仍按 `sphere.inlet_outlet` 定义。远场参考速度取案例初始速度，参考密度取 `outlet_rho` 或 `sphere.outlet_density`。

均匀场可设置 `case.boundary_x/y/z=symmetry`，对应 `geometry.is_periodic` 设为 0。该理想滑移／对称面按镜面反射处理，可与周期面、无滑移面及 x 速度入口／密度出口组合。开放面与对称面的交线优先保留固体反射，其余缺失方向由开放边界补齐；球体分层案例设置 `sphere.side_symmetry=1` 与 `geometry.is_periodic=0 0 0`，生成 V13 包；该选项与 `sphere.side_far_field=1` 互斥。

静态 Type II 缓冲区按计算域六个外边界面定义。要启用某一面的缓冲层，必须在前处理输入中显式填写该面的 `thickness_cells`（L0 格数）；未填写或设为 0 即关闭。六面缓冲须逐面填写六个厚度，程序不会自动采用 24／12 格厚度。启用面的 `maximum_strength` 可以分别填写，未填写时为 0.15。以下是 x-max 尾流出口 24 格、其余五面各 12 格的显式配置示例：

```text
sponge.x_min.thickness_cells = 12
sponge.x_min.maximum_strength = 0.15
sponge.x_max.thickness_cells = 24
sponge.x_max.maximum_strength = 0.15
sponge.y_min.thickness_cells = 12
sponge.y_max.thickness_cells = 12
sponge.z_min.thickness_cells = 12
sponge.z_max.thickness_cells = 12
```

`x_min` 须对应速度入口、`x_max` 须对应固定密度出口；y/z 面须对应开放远场边界。每个面覆盖整个横截面，局部强度从缓冲内缘向域外边界按二次剖面增加。重叠格点采用 `min(sqrt(sum(beta_face^2)), max(beta_max,face))`，式中最大值只取覆盖该格点的面；对面厚度之和须小于该轴 L0 长度。所有面共用入口速度和出口密度给出的远场参考态。分层案例的缓冲区须与首个细层 patch 隔至少一个 L0 格点。前处理按网格块写 V17 `SpongeStrength` 稀疏场；求解器按本次 rank 映射读取，运行时不再计算区域叠加。旧式宽度输入和旧包已停用，须重新生成 V17 包。

均匀场可设置 `case.rho/ux/uy/uz`、`case.force_x/y/z` 和逐轴 `case.boundary_x/y/z`；默认密度为 1、速度与力为 0、三轴周期。球体布局与专项输入见[分层球体案例](../../Benchmarks/RefinedSphere3D/README.md)，包版本和求解器诊断见[总体说明](../README.md)。

多节点测量使用[T60_preprocess_multinode.py](../../Benchmarks/RefinedSphere3D/T60_preprocess_multinode.py)。当前脚本使用 Open MPI 的 rank 环境变量和 GNU `/usr/bin/time`。它先检查各节点能访问可执行程序、输入、布局和共享输出目录，再记录各 rank 的用时及峰值内存；其输出目录须预先不存在。示例：

```sh
python3 Benchmarks/RefinedSphere3D/T60_preprocess_multinode.py \
  /shared/bin/lbm3d_preprocess /shared/cases/sphere/inputs \
  /shared/results/preprocess_d192_2nodes \
  --ranks 8 --threads-per-rank 7 --min-hosts 2 \
  --mpirun-args='--map-by ppr:4:node:PE=7 --bind-to core'
```

前处理相关验证包括案例包分布式读写 `T15_case_package.py`、V13/V15/V17 球体包 `T33_sparse_sphere.py`，以及源码树外的[安装包消费者](../../Tests/PackageConsumer/CMakeLists.txt)；各测试按其说明选择前处理和求解器构建。

CPU 前处理路线的历史构建核对见[后端分离记录](../../Tests/preprocess_cpu_only_20261206.json)，小型分布式案例的地址与未定义行为检查见[Sanitizer 记录](../../Tests/preprocess_sanitizer_20261206.json)。D48／D96 的单线程 MPI rank 对照见[扩展记录](../../Benchmarks/RefinedSphere3D/v13_preprocess_d48_d96_omp1_rank_scaling_20261206.json)，峰值主机内存见[内存记录](../../Benchmarks/RefinedSphere3D/v13_preprocess_memory_lifetime_20261206.json)。这些记录对应当时的源码和构建，不替代当前改动的回归测试。
