# 前处理程序

> 前处理将固定 STL 的 EB2 几何与反射计划写入 V24。普通反射和[固定曲壁 WMLES](../../Examples/InputNames.md#固定曲壁-wmles)共用这套数据。曲壁取样计划在求解时按实际分区建立。旧研究包的采样和保护块不再使用，迁移见[输入说明](../../Examples/InputNames.md#模型和载荷)。

以下 AMReX 参数示例仅供[开发测试](../../Tools/regression_selection.md#开发测试入口)。交付命令只接受 `--config FILE` 或 `--check-config FILE`。

`exaflow_preprocess` 用三维 MPI/OpenMP、双精度的 CPU AMReX 构建。它把案例定义转换成可由求解器分布式读取的**初值案例包**；前处理和求解器使用各自匹配的 AMReX 构建及独立的构建目录。

写入 V24 的 `InitialMacros` 和 `SpongeStrength` 时，CaseIO 借用主机可读、无幽灵格的只读 FAB，直至同步写入返回。每进程按最大实际批次一次预留拼接缓冲，每次最多传输 32 MiB。大块按偏移分批。只有本进程相邻块等长且全部字节一致时才沿用内容摘要，负零与正零分别处理。每块仍写入完整数据，按自己的块号和偏移计算索引校验。该容量限制只针对写场拼接缓冲，读取、断点和总进程峰值另计。

## 逐面状态

[单层均匀流](../../Examples/InputNames.md#六面边界)支持逐面速度、密度与独立壁面，写入 V24。其入口与出口限同一轴。固定 STL 仍由 V24 存储，使用共用参考状态和受限面型。读取 V18 试制包会被拒绝。

## 固定边界的几何来源

固定边界统一由 CPU AMReX EB2 重建。前处理构建和导出安装包都要求三维 MPI/OpenMP、DOUBLE、EB。STL 只提供输入和校验依据。所有算例的 Header、Manifest 和 Complete 统一使用 **V24**，独立 CPU 读取程序可以按新的 MPI 分区回读。CUDA 求解器按本次 MPI 分区读 V24，执行最细层 AA 反射和载荷归约。固定边界旧包须重新生成。请求表面密度输出时，早期缺少面片的 V24 也须重新生成。

`surface.eb_subdivisions` 指定最细输运格每轴的 EB2 子格数，默认 4，允许 2、4、8。提高分辨率会增加内存和时间。每个输运格的子格数为 N³，每条路径最多执行 N 个子步。一次输入只使用一套分辨率。固定 `eb2.small_volfrac=1e-12`、`eb2.cover_multiple_cuts=false`，不接受旧切割容差。原始面片 ID 只标识输入文件，不承担 EB2 边界编号。

最细层瓦片的节点域与几何包围盒相交时，先用一个 AMReX `BaseFab` 缓存节点符号，供瓦片分类与 EB2 重建共用。缓存按 `EB2::GFab::ng` 覆盖水平集的幽灵节点，并裁剪至几何包围盒。分类仍只检查原节点域。纯流体和纯固体瓦片分类后直接返回，混合瓦片完成重建后释放缓存。缓存外查询沿用原有有序线段，边截距仍取双精度原始交点。

输运构建先给块内及一层输运幽灵格中的切割子格按固定顺序编号，用 `BaseFab<int>` 定位 `PODVector` 中的八个权重。各子格独立拟合，随后只读。候选源格按原遍历顺序汇总。生成梯度模板前释放临时权重、候选列表和输运结果数组，保留格体积、一阶矩和已接受的源格索引。上述临时数据均不写入 V24。

构建 `lbm3d_eb_transport_contract`、`lbm3d_eb_package_contract` 和 `lbm3d_preprocess_contract` 后，分别运行 [T69](../../Tests/Preprocess/eb_transport_20261212.md) 和 [T70](../../Tests/Preprocess/eb_package_20261212.md)。[方法契约](../IBM/METHOD.md#v24-的几何和所有权)定义坐标系、法向、共享格面归属和双端守恒。

## 功能与职责边界

| 环节 | 前处理负责 | 求解器负责 |
| --- | --- | --- |
| 网格 | 建立 L0 网格块与固定 2:1 加密层级；可读取稀疏矩形布局，不保存前处理 rank 归属 | 按本次 MPI rank 数由 AMReX 分配块，按包内几何推进 |
| 初态 | 案例通过 `PreprocessCase::initial_condition` 填入密度和三维速度；逐层并行写出四分量 `InitialMacros` | 由宏观初态生成 D3Q19 平衡分布函数并编码 AA 存储 |
| 物理设置 | 保存逐面边界条件、可选均匀体积力、稀疏缓冲强度和 `dimensionless` 单位约定 | 实施边界、Guo 力项和数值推进；从运行输入读取 `physics.nu` |
| 固定几何 | 从 EB2 子格汇总体积、质心、边界和开口，推导 D3Q19 反射计划 | 最细层按 V24 做 AA 写回 |
| 运行控制 | 不保存停止条件或诊断选项 | 求解驱动器控制步数和停止条件；求解器入口按需执行诊断 |

`preprocess.cpp` 调用注册的工厂、读取 `surface.stl_file` 参数并组织写包。`PreprocessGrid.*` 通过 AMReX 构造网格。`InitialMacroWriter.H` 约束初态填写。`StlSurface.*` 分片读取曲面，`DistributedSurfaceValidation.*` 完成拓扑和自交检查。`EbSurface.*` 按格线分配交点并向需要的块路由，`EbGeometry.*` 在本地有界区域调用 AMReX EB2。`EbTransport.*` 生成反射计划，`EbAudit.*` 检查共享面、梯度、源端和目标端。`CaseIO/` 负责包格式与并行 I/O。STL 文件选择独立于 `case.kind`；案例通过 `PreprocessCase` 声明是否要求 STL，以及可选的面数预期。宏观初态路径不使用 D3Q19；只有 Surfel 静态输运计划及其包校验使用 `Model/D3Q19.H` 中的方向定义。前处理不链接数值核心，也不解释 AA 奇偶存储或碰撞后的分布函数。

[注册表](CaseRegistry.cpp)同时用于用户配置与原生 AMReX 输入。`case.type=uniform` 、`case.type=fixed_stl` 和[静止多体](../../Examples/Assembly/README.md) `case.type=assembly` 都使用原生 `case.kind=uniform`。后两者在用户配置中要求 STL 和分层设置。默认构建还包含 `tgv`、`square_duct` 和 `sphere_static`。精简构建关闭 `LBM_BUILD_BENCHMARK_CASES`，只编入均匀初态工厂，仍能处理已有的固定 STL 输入。

新增案例按[接入步骤](../CoreExtensions.md#添加前处理案例)提供专用输入和初态工厂。解析层可返回规定三个轴向边界的 `RequiredFaces`，或通过 `VelocityInput` 提供初速度、参数映射和可选的体积力读取函数。共有的周期配对、入口、海绵和加密规则留在 [PreprocessInput.cpp](PreprocessInput.cpp)。

闭合单体几何可配合 `uniform` 或 `sphere_static` 初态案例使用；`sphere_static` 要求提供 STL。需同时配置稀疏分层布局，例如在现有输入中加入：

```text
case.kind = sphere_static
surface.stl_file = /shared/cases/body.stl
surface.eb_subdivisions = 4
```

STL 顶点须直接使用本案例的无量纲物理坐标。`sphere.radius` 与 `sphere.center_x/y/z` 只用于可选的尾流初态扰动；`sphere.subdivisions` 是球体回归脚本的可选面数核对参数，不负责生成几何。

## 数据流与并行方式

1. 无稀疏布局时，AMReX 根据输入构建 L0 网格块；指定 `refinement.layout_file` 时，文件中的 L0 块为准，前处理检查其无重叠且完整覆盖基础域，再为并行写入临时分配本次 rank。`refinement.n_levels` 和逐层矩形区域定义固定加密。
2. MPI rank 只生成并写入自己拥有的网格块；初始宏观场由 rank 内 OpenMP 线程填充，通过 Parallel HDF5 按层并行写出并释放暂存场。
3. 固定 STL 的有效格流体记录按层写入 `LevelN/Surfels/Blocks.h5`。最细层的边界、开口、多次反射路线和梯度写入 `EB2/Blocks.h5`，用文件内的 `Index` 定位 `Records`。可视化多边形单独写入最细层的 `SurfelFacets/Blocks.h5`，不参与反射权重计算。空块保留版本和块身份。
4. 所有分片关闭、状态归约、`Header` 与绑定各档案身份及 `EbWork` 分区代价表的 V24 `Manifest` 写入都成功后才发布 `Complete`。读取时由 `ReadRefinedFluidBoxes` 和 `ReadEbBlocks` 按本次映射分工。V24 禁止混入旧流体或反射记录。

求解器按本次 MPI 作业中的 rank 数调用 AMReX `DistributionMapping`；MPI 启动配置决定每个节点启用多少 rank/GPU。当前映射按同等 rank 容量工作，不按异构 GPU 的显存或算力设置权重。

[STL 分片读取](StlSurface.cpp)和[分布式校验](DistributedSurfaceValidation.cpp)共用内部库 `lbm3d_stl`。`lbm3d_distributed_records` 只负责按进程交换记录。单进程直接转移缓冲区所有权，多进程按发送方顺序解码。记录可跨同一发送方的消息块。各发送方的末尾必须落在完整记录的边界。闭合性检查通过后，边表转成邻接记录。连通性遍历按全局已访问面片数和新增待访问数决定是否继续。见[快速检查](../../Tools/regression_selection.md#固定-stl-快速检查)。

所有进程须能访问内容相同的二进制 STL。MPI-IO 按 50 字节面片分片读取，面片 ID 取文件中的记录序号。FP32 顶点读入后按 FP64 计算。顶点顺序决定外法向，文件中的 facet normal 不参与计算。支持闭合、外向、无自交、连通、属数为零的单个固体，允许非凸外形。几何与各域面的距离须大于一格 L0 格宽，边界及输运支撑需留在最细层有效覆盖区。节点间薄壁、窄缝或同一输运格内的断开流体可能导致拒绝。遇到分辨率问题须检查 STL 和局部格宽并加密。输入探针不能证明任意复杂曲面在给定分辨率下均已解析。球体 Re=250／100／300 物理验收尚未完成。案例包只提供四分量宏观初值。精确恢复分布函数状态须使用[断点](../README.md#并行-hdf5-断点)。

### 面元写出与峰值内存

面元法向和顶点按原有 17 位有效数字写出。在经典区域设置和就近舍入下，普通 FP64 数值用 `std::to_chars` 的 general 格式转换。正负零、次正规值、特殊值及其他格式环境沿用原有流输出。CPU 回归 [T70](../../Tests/Preprocess/T70_eb_package.py) 在小球跨分区读回时，用原生支撑表绑定校验解析后的面元几何。

在使用 glibc 的 CPU 前处理进程中，最细层 EB 几何和输运审计结束后，每个进程在构建支撑表前调用一次 `malloc_trim(0)`，尝试把已空闲的堆页归还给操作系统。实际收益取决于分配器和工作负载。其他平台沿用通用路径。如需比较或关闭，在前处理构建的 C++ 编译选项中加入 `-DLBM_PREPROCESS_DISABLE_MALLOC_TRIM`。该操作不改变网格归属和案例包格式。

## 构建与运行

为 EB2 迁移准备三维、MPI、OpenMP、DOUBLE 的 CPU AMReX。配置 AMReX 本身时使用与求解器相同 MPI 的并行 HDF5，传入 `-DAMReX_EB=ON -DAMReX_HDF5=ON`，确认安装的 `AMReXConfig.cmake` 中 `AMReX_EB` 为 `ON`。随后在项目根目录构建前处理程序。

```sh
cmake -S . -B build-preprocess-cpu -DCMAKE_BUILD_TYPE=Release \
  -DAMReX_DIR=/path/to/cpu-amrex/lib/cmake/AMReX -DLBM_PREPROCESS_ONLY=ON
cmake --build build-preprocess-cpu --target exaflow_preprocess lbm3d_preprocess_contract -j
```

例如生成 TGV 初值包，再用单独构建的求解器运行：

```sh
OMP_NUM_THREADS=4 mpiexec -n 2 build-preprocess-cpu/lbm3d_preprocess_contract \
  Benchmarks/TGV3D/inputs_smoke_64 case.kind=tgv package.path=/shared/tgv-case
mpiexec -n 4 build/lbm3d_solver_contract \
  package.path=/shared/tgv-case physics.nu=0.06 max_step=100
```

前处理输入需要 `package.path`、`case.kind`，以及 AMReX 的 `geometry.prob_lo/hi`、`geometry.is_periodic`、`amr.n_cell`；当前入口要求 `amr.max_level=0`，更细层由 `refinement.*` 定义。案例边界须与几何周期性一致。`package.path` 必须位于所有参与计算的节点可访问的文件系统。上述 TGV 输入文件还含有求解器运行参数；前处理不会把其中的黏度或步数写入案例包。运行时按每个 rank 分配的物理核心数设置 `OMP_NUM_THREADS` 并绑定线程。

常用的前处理选项：

| 选项 | 作用 |
| --- | --- |
| `package.surfel_write_threads=N` | 设置每 rank 的 Surfel 记录大小统计线程数，默认最多 4；不改变数值记录 |
| `refinement.n_levels=N`、`refinement.levelN.parent_boxes` | 区域模式逐层提供父层索引闭区间。固定 STL 可改用 `refinement.layout_file` 读取精确分块 |
| `surface.eb_subdivisions` | 每轴 EB2 细分数，可选 2、4、8，默认 4 |

均匀场的 y/z 可设置 `case.boundary_y/z=far_field`，并将相应 `geometry.is_periodic` 分量设为 0；球体使用 `sphere.boundary_y=far_field` 和 `sphere.boundary_z=far_field` 同时开放 y/z 四面，x 仍按 `sphere.inlet_outlet` 定义。固定几何逐面指定的开放边界值经一致性检查后映射到 `case.open_velocity` 和 `case.outlet_rho` 或 `sphere.outlet_density`，与初态独立。

均匀场可设置 `case.boundary_x/y/z=symmetry`，对应 `geometry.is_periodic` 设为 0。该理想滑移／对称面按镜面反射处理，可与周期面、无滑移面及 x 速度入口／密度出口组合。开放面与对称面的交线优先保留固体反射，其余缺失方向由开放边界补齐；球体分层案例设置 `sphere.boundary_y=symmetry` 和 `sphere.boundary_z=symmetry` 与 `geometry.is_periodic=0 0 0`，生成 V24 包。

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

`x_min` 须对应速度入口、`x_max` 须对应固定密度出口；y/z 面可为开放远场或法向参考速度为零的镜面。球体可成对指定 `sphere.boundary_y=symmetry` 和 `sphere.boundary_z=far_field`，不与旧式侧面开关混填。每个面覆盖整个横截面，局部强度从缓冲内缘向域外边界按二次剖面增加。重叠格点采用 `min(sqrt(sum(beta_face^2)), max(beta_max,face))`，式中最大值只取覆盖该格点的面；对面厚度之和须小于该轴 L0 长度。所有面共用入口速度和出口密度给出的远场参考态。分层案例的缓冲区须与首个细层 patch 隔至少一个 L0 格点。前处理按网格块写 `SpongeStrength` 稀疏场，有无 STL 均使用 V24；求解器按本次 rank 映射读取，运行时不再计算区域叠加。旧式宽度输入和旧包已停用，须按上述格式重新生成。

均匀场可设置 `case.rho/ux/uy/uz`、`case.force_x/y/z` 和逐轴 `case.boundary_x/y/z`；默认密度为 1、速度与力为 0、三轴周期。球体布局与专项输入见[分层球体案例](../../Benchmarks/RefinedSphere3D/README.md)，包版本和求解器诊断见[总体说明](../README.md)。

### CPU 快速回归与规模验证

对照同一输入、相同全局分块及初态、含原生表面支撑表的 V24 EB2 包时，可使用[逐块比较工具](../../Tests/Preprocess/compare_spatial.py)。保留历史包原件及其全部分片，候选包写入新目录。先确认参考包的输入、布局、读回记录和版本可追溯。仅存索引或日志时，用对应基线补生成一次参考包。以下命令在源码根目录执行，`CPU` 指向本次可信的 CPU 构建，`REF` 和 `NEW` 指向两个完整的案例包。

```sh
set -e
python3 -B Tests/Preprocess/test_compare_spatial.py
for package in "$REF" "$NEW"; do
  report=$(mpirun -np 2 "$CPU/lbm3d_eb_package_contract" "package.path=$package") || {
    printf '%s\n' "$report" >&2
    exit 1
  }
  printf '%s\n' "$report"
  test "$(printf '%s\n' "$report" | grep -cx 'EB_TEST_MPI_FINALIZED')" -eq 1
done
cmp "$REF/Header" "$NEW/Header"
cmp "$REF/Complete" "$NEW/Complete"
python3 -B Tests/Preprocess/compare_spatial.py "$REF" "$NEW" --build "$CPU"
```

CPU 读回检查发布标记、包清单绑定及 EB 输运，核对启动器退出码和唯一的 `EB_TEST_MPI_FINALIZED` 标记。已验证且未变化的参考包可复用读回证据。比较工具需要 Python 3.10 及以上和 h5py，逐层按全局块号核对 `InitialMacros` 四分量和可选的 `SpongeStrength` 单分量，保留正负零差异。工具还检查 EB 记录、面片、支撑表及三张 EB 表。各包分别验证索引和载荷，允许物理偏移及分片方式不同。可一次传入多个候选目录。省略 `--build` 时使用 Python 校验，指定时可复用可信构建中的 `liblbm3d_eb_profile.so`。仅比较几何的测试仍按原专项判据执行。

单工作站按需使用 [T72](../../Tests/Preprocess/T72_eb_scale.py) 的五层 D96 案例验证写包、重映射回读和 PMPI。不传 `--solver` 时只运行 CPU 路径，两卡推进需另行选择。见[选测与规模上限](../../Tools/regression_selection.md#球体规模)。[旧 D192 记录](../../Tests/IBM/eb_delivery_20261212.md)仅供追溯。

多节点测量使用[T60_preprocess_multinode.py](../../Benchmarks/RefinedSphere3D/T60_preprocess_multinode.py)。当前脚本使用 Open MPI 的 rank 环境变量和 GNU `/usr/bin/time`。它先检查各节点能访问可执行程序、输入、布局和共享输出目录，再记录各 rank 的用时及峰值内存；其输出目录须预先不存在。示例：

```sh
python3 Benchmarks/RefinedSphere3D/T60_preprocess_multinode.py \
  /shared/build-cpu/lbm3d_preprocess_contract /shared/cases/sphere/inputs \
  /shared/results/preprocess_d96_2nodes \
  --ranks 8 --threads-per-rank 7 --min-hosts 2 \
  --mpirun-args='--map-by ppr:4:node:PE=7 --bind-to core'
```

前处理相关验证包括案例包分布式读写 `T15_case_package.py`、V24 生产包 `T70_eb_package.py`，以及源码树外的[安装包消费者](../../Tests/PackageConsumer/CMakeLists.txt)；各测试按其说明选择前处理和求解器构建。

CPU 前处理路线的历史构建核对见[后端分离记录](../../Tests/preprocess_cpu_only_20261206.json)，小型分布式案例的地址与未定义行为检查见[Sanitizer 记录](../../Tests/preprocess_sanitizer_20261206.json)。D48／D96 的单线程 MPI rank 对照见[扩展记录](../../Benchmarks/RefinedSphere3D/v13_preprocess_d48_d96_omp1_rank_scaling_20261206.json)，峰值主机内存见[内存记录](../../Benchmarks/RefinedSphere3D/v13_preprocess_memory_lifetime_20261206.json)。这些记录对应当时的源码和构建，不替代当前改动的回归测试。

## 固定物理区域和并行写包

用户入口 `--config` 使用[命名物理区域或精确布局](../../Examples/InputNames.md#用物理坐标指定加密区域)。固定 STL 的区域布局默认启用[固体内部整块粗化](../../Examples/RefinementDesign.md#固体内部整块粗化)。原生开发输入须显式开启粗化，布局导出保存最终分块。

开发输入统一使用 `refinement.mode=regions` 和 `refinement.levelN.parent_boxes`。每组六个整数为父层的 x、y、z 下界和 x、y、z 上界，均含端点。L0 间距为 1 且原点为零时，L1 的物理区域 [8,24)³ 对应 `refinement.level1.parent_boxes = 8 8 8 23 23 23`。旧开发脚本须迁移 `coarse_lo/hi` 及 `levelN.regions`。普通用户继续提供命名物理区域。

前处理的所有层由同一套 AMReX `AmrMesh` 持有几何、分块及映射。EB2 路由、保护判据和布局导出直接读取当前层级。标签覆盖与两父格保护均使用 AMReX 整组 BoxArray 包含查询。粗化从最细层向上进行，非最细层由 MFIter 遍历本进程拥有的块，通过已保留子层的粗投影执行两格扩展相交查询，再合并各进程的保护标记。仅在校验和写包时生成临时的 `RefinedLevelInput` 视图。普通密集分层要求完整矩形，按父格分块后细化，边缘块可比常规块窄。固定 STL 对区域并集打标聚类，允许多块及孔洞。精确布局直接导入 BoxArray，沿用记录顺序。保护判据只读布局，逐层合并标记后由网格模块筛选完整块并重建变化层的映射。原有分布及输运计划不得用于变化后的布局。

移除旧输入 `package.nfiles` 和 `package.vismf_noutfiles`。初态、缓冲场、EB2、逐层流体几何和表面面片各自生成 `Blocks.h5` 与校验文件 `Identity`。`EbWork` 仍提供分区计数。另写 `EbRoutes` 供 `locality_sfc` 使用。每个源格、入射方向内按目标格和出射方向去重，偶步定位到目标反向偏移一格的 AA 槽，奇步定位到目标自身。每行保存无序块对和偶、奇步 FP64 标量个数。CPU 按块对先局部汇总，再通过 AMReX Gather/Gatherv 汇总到 I/O rank。表头绑定 EB2/Identity，表尾校验行内容。V24 Manifest 绑定两份提示，发布后缺失或内容不符会在分区前被拒绝。详见[读写与续算](../README.md#并行-hdf5-断点)。

### 固定反射采样依赖

生成最细层记录时，在释放流体体积数据前构造 `EbSamples`。每行依次保存偶步和奇步方向数、升序且不重复的相关块 ID。CPU 按采样格归属汇合请求，对梯度方向做并集，奇步额外合入有正流体体积且该方向未显式反射的隐式前驱。偶步前驱归属与写入槽相同，无跨 rank 发送。每个集合包含采样格所属块和请求块，相同集合只记录一次。

对任意求解映射，单相位发送字节等于各行方向数乘以该行不同 rank 数减一，再乘以 8 后求和。多个请求块同属一个 rank 时只计一次。该表服务于 CPU 分区评分，运行期仍由原有掩码去重和交换。生产前处理同时生成 `EbRoutes` 与 `EbSamples`，写入 V24 主清单。SDK 写入器也必须生成两张表，空表仍须绑定清单。发布后不得删除、增加或改写任何一份表，否则须重新前处理。
