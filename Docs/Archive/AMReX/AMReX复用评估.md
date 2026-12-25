# AMReX 26.11 复用评估（接入前记录）

2026-12-12 · 以 D96 六面缓冲长方体布局为例。建议优先复用多层数据处理、诊断输出和性能剖析能力。生产求解器、前处理和上游库均保持原样。候选接口的可用性以本机 26.11 安装头文件及 CMake 配置为准，链接指向上游在线说明。

以下为接入前评估。接入后的范围和限制见[实施记录](../../../Tests/Reviews/amrex_ax01_06_restart_20261213.md)。

## 已有基础

两套工作站构建均为 3D、MPI、DOUBLE，CMake 限制见 [CMakeLists.txt](../../../CMakeLists.txt#L12)。从生成 D96 案例所用 b、gpu 构建的 AMReX_DIR 追到各自的 AMReXConfig.cmake，得到下表。

| 功能 | CPU 前处理 | CUDA 求解器 |
| --- | --- | --- |
| 安装 | amrex-26.11-cpu-omp-eb-install-20261212 | amrex-26.11-install-3d-mpi-cuda |
| OpenMP / CUDA | 开 / 关 | 关 / 开 |
| EB / AMRLEVEL | 开 / 开 | 关 / 开 |
| PARTICLES / LSOLVERS | 关 / 关 | 开 / 开 |
| TinyProfiler、基础与内存剖析、FFT、HDF5、Conduit、Ascent、MPI_THREAD_MULTIPLE | 关 | 关 |

项目已直接使用 BoxArray、BoxList、AmrMesh 建基础网格、自动 DistributionMapping、MFIter、GPU 并行循环、ParReduce、VisMF、ParallelCopy、部分 FillBoundary 和 EB2。下文讨论未直接调用的接口或尚未使用的功能。已安装某个模块不代表生产程序已经调用。

## 一、优先验证的三个方向

### 1. 按有效网格直接写截面

[SamplePlane.cpp](../../../Source/Output/SamplePlane.cpp#L144) 以最细层在整个域上的像素数为基准，分块取样、归约到 rank 0，输出 ASCII，再由 [effective_plane_vtk.py](https://github.com/EITAeroacoustics/LBM3D/blob/1467d7283121241729981b27b90d4f7b69ced7f9/Benchmarks/RefinedSphere3D/effective_plane_vtk.py) 合并重复值。现有分块限制了峰值暂存，输出量仍随全域最细分辨率增长。

工作站 eb15/box/vis100 文件实测如下。两份中间文件总量约为最终文件的 55.36 倍，不能把字节比直接当作性能增益。

| 文件 | 中间网格字节 | 实际网格字节 |
| --- | ---: | ---: |
| center_y，x-z | 419,141,439 | 7,559,998 |
| center_z，x-y | 417,102,700 | 7,545,479 |

[MultiFabUtil](https://amrex-codes.github.io/amrex/docs_html/doxygen/AMReX__MultiFabUtil_8H_source.html) 的 get_slice_data 返回继承原块所有权的单层切片。makeFineMask 可按细层覆盖标记粗格。两者适合做独立核对。生产路径应逐层将切平面与 BoxArray 求交，只在相交区域用 PhysicalPopulationReader 取宏观量，剔除细层覆盖区，按本地所有权写有效面片，并行元数据最后发布。输出分片的数量、吞吐和空 rank 需一起控制。可对照 [AMReX Plotfile](https://amrex-codes.github.io/amrex/docs_html/IO.html) 或 VTK 并行格式，保留 ParaView 工作流。

限制：get_slice_data 输入是格心 MultiFab，当前状态是 FP32 偏差编码的 19 分量原地 AA，直接取分量不会得到物理速度。避免为切片构造全域四分量宏观场。makeFineMask 的整层 iMultiFab 也不宜常驻；[CoveredCellPlan](../../../Source/Solver/CoveredCellPlan.H) 已有稀疏区域表示。ReduceToPlaneMF2Patchy 做投影求和，用于积分，不直接取指定位置的截面。

验收应覆盖奇偶步、无本地截面的 rank、跨层边缘以及 1／2／4 rank；逐格比较位置、层号、格宽、ρ、三分量速度及唯一所有者，核对完整输出时间和逐 rank 内存。此次只核对几何计数。

### 2. 用性能剖析结果决定分区

[GridMappingPlan.cpp](../../../Source/Application/GridMappingPlan.cpp) 当前按层构造自动映射。安装版的 [makeSFC 和 makeKnapSack](https://amrex-codes.github.io/amrex/docs_html/LoadBalancing.html) 可接收逐块成本向量。先沿用 [T74](../../../Tests/Core/T74_mpi_profile.py) 获取层、rank、通信量和等待时间。另建 AMReX_TINY_PROFILE=ON 的验证依赖，在前处理、AA、层间、反射、输出阶段加 [BL_PROFILE](https://amrex-codes.github.io/amrex/docs_html/AMReX_Profiling_Tools.html) 范围，检查最大值与平均值。异步 GPU 的主机时间需结合设备计时，避免为了计时在生产路径增加同步。

若存在可重复热点，再用有效格数、反射源与目标、层间面、缓冲工作量及实测耗时拟合权重，先试加权 SFC。每次按求解器实际 rank 重新映射；静态包可提供逐块成本，不保存 rank。保留 Halo Begin/Finish 和主机暂存。需要同时核对跨 rank 方向数、消息数、层间路由、空 rank、峰值显存和端到端步耗时。改变推进路径时另按项目规则做 SquareDuctScaling 和 D96 同布局专项验证。

### 3. 复用 EB2 解析几何做误差分解

前处理已用 [EbShop](../../../Source/Preprocess/EbSurface.H) 向 EB2 提供分布式节点符号和边交点。可在测试中使用 [EB2::GeometryShop](https://amrex-codes.github.io/amrex/docs_html/EB.html) 配合 SphereIF、PlaneIF、CylinderIF、布尔组合及变换，给同一套 EB2 重建提供解析输入。优先检查球体平移、半径、体积、一阶矩、法向、表面积和 D3Q19 闭合，再独立改变 STL 细分与流体网格。两条输入都走 EB2。WriteEBSurface 可用于前处理几何排查，不能代替求解后的流体侧顶点密度。

26.11 的 Src/EB/AMReX_EB_STL_utils.cpp 在 STLtools 初始化时广播全部三角形，不能以此替换当前大模型分片读取。EB2 的普通几何量也不提供 D3Q19 多次反射路径与 AA 唯一写入者。

## 二、其余候选与边界

| 能力 | 当前可用性 | 项目适配判断 |
| --- | --- | --- |
| [TagBoxArray、ErrorEst、MakeNewGrids](https://amrex-codes.github.io/amrex/docs_html/AmrCore.html) | CPU 已有 | 可从切格带、尾流范围或上一轮误差分布生成固定布局候选。保留人工指定的物理包围盒作为基准，复核两父格保护、最细层支撑、海绵间距和小块数量。暂不扩展到运行时重网格。 |
| [FillPatchTwoLevels](https://amrex-codes.github.io/amrex/docs_html/doxygen/AMReX__FillPatchUtil_8H.html)、average_down、[FluxRegister](https://amrex-codes.github.io/amrex/docs_html/doxygen/classamrex_1_1FluxRegister.html) | 两端已有常规接口 | 与 [VLES 规划](../Research/VLES技术调研与实施规划.md) 中独立 k、ε 有限体积标量较匹配。先验证常规网格的时空插值、限制和通量回补，再处理有效体积及正性。GPU 当前无 EB，V18 静态记录不会自动成为 EB factory。现有 AA 逐方向半步、整步传播继续由 CoarseFineInterface 负责。 |
| [NFilesIter](https://amrex-codes.github.io/amrex/docs_html/doxygen/classamrex_1_1NFilesIter.html)、VisMF 文件数控制 | 已有 | 面向大量逐盒 EB2 分片的文件聚合候选。需保留逐盒索引和校验，验证跨 rank 随机回读及失败处理。聚合可能引入串行等待，先测共享文件系统。 |
| [VisMF](https://amrex-codes.github.io/amrex/docs_html/doxygen/classamrex_1_1VisMF.html)、VectorIO、AsyncOut | 已有部分能力 | VisMF 已写初态与缓冲；26.11 公共读写接口不直接支持本项目 fMultiFab。VectorIO 能读写 float 流，不提供完整分布式重启。遵循[既定重启约束](../../../LBM3D实施任务.md#parallel-hdf5-统一存储)，保留原始 AA 槽位、奇偶步、静态包身份和跨 rank 恢复。异步输出需核算附加内存，共享文件的后台 MPI 路径还受线程级别限制。 |
| [FFT::R2C](https://amrex-codes.github.io/amrex/docs_html/FFT.html) | 需重编 | 优先用于均匀周期 TGV 的分布式空间能谱及未来 VLES 核查。球体载荷的一维时间谱无需为此增加依赖。 |
| [MLMG](https://amrex-codes.github.io/amrex/docs_html/LinearSolvers.html) | CUDA 已有普通线性求解器 | 将来有隐式扩散或泊松方程再评估。显式弱可压 LBM 无需增加压力投影。 |
| [ParticleContainer](https://amrex-codes.github.io/amrex/docs_html/Particle.html)、DenseBins、NeighborList | CUDA 已有 | 适合将来的示踪粒子或移动数据检索。当前固定探针和预计算反射计划没有迁移需求。 |
| HDF5、Conduit、Ascent | 两端均未开 | 大规模共享文件或在线可视化有明确需求再引入。优先减少重复的截面数据，保留现有球面并行 VTK。 |

## 三、独立 CPU/MPI 试验

D96 长方体五层布局共 197 块，布局 SHA-256 为 aabd6360946860cf78a2d86d9e7c61602fdf332cd20313bfcf4da8abce3ec33b。测试用 AMReX 26.11 CPU MPI/OpenMP EB，2 线程，1／2／4 rank。每层构造单分量常数测试场，细层覆盖处置零，在 y 或 z = 96.0625 取非插值切片并归约。三个进程数均得到每面 54,816 格，与已导出的 VTK 单元数相同。没有检查 GPU 宏观量数值。

下表为四进程静态布局模拟。原始格数包含后续被覆盖的单元。自动映射和以格数加权的 SFC 在这两项指标上相同。按每个源块沿 D3Q19 的 18 个非静止方向平移一个格，和其他 rank 同层目的块求交并累加有向格数。

| 层 | 自动最大/平均格数 | 背包最大/平均格数 | 自动跨 rank 链接 | 背包跨 rank 链接 |
| --- | ---: | ---: | ---: | ---: |
| L0 | 1.037 | 1.037 | 435456 | 865856 |
| L1 | 1.544 | 1.053 | 56000 | 97728 |
| L2 | 1.210 | 1.025 | 190528 | 315392 |
| L3 | 1.026 | 1.026 | 374208 | 554624 |
| L4 | 1.000 | 1.000 | 325120 | 1087232 |

按每粗步各层执行 1、2、4、8、16 次加权，链接数为 9,505,152 和 24,155,584。该指标只描述同层几何切分，不包含覆盖裁剪、实际 AA 奇偶收发、层间和反射消息，不能换算成实测耗时。生产进程的内存状态也可能影响映射。当前证据不支持直接切换到按格数做背包分配。

本地复核材料在 runs/amrex_reuse_20261212，包含 probe.cpp、probe.log 和 refinement_layout.txt。独立测试不链接求解器。将 p 指向 CPU 版 AMReX 安装根目录后，在该目录执行：

```sh
mpicxx -std=gnu++20 -O2 -fopenmp -DAMREX_SPACEDIM=3 -I"$p/include" probe.cpp "$p/lib/libamrex_3d.a" -o probe
export OMP_NUM_THREADS=2
for n in 1 2 4; do
  mpirun --bind-to none -np "$n" ./probe refinement_layout.txt
done
```
