# exaflow 求解器

> 默认层流与普通反射。启用 Smagorinsky LES 后可在指定工况选择[平壁通道](../Examples/ChannelWMLES/README.md)或[固定 EB2 曲壁 WMLES](../Benchmarks/CurvedWMLES/wall_io.md)。[历史 LES 基线](https://github.com/EITAeroacoustics/LBM3D/blob/exaflow-les-baseline-20261219/Release/LES/README.md)只覆盖当时的模型组合。

当前范围见[项目目标](../项目目标.md)，进度见[实施任务](../LBM3D实施任务.md)。[版本基线](../BASELINE.md)区分源码标签、工程版本与文件格式。

以下 AMReX 参数示例仅供[开发测试](../Tools/regression_selection.md#开发测试入口)。交付命令只接受 `--config FILE` 或 `--check-config FILE`。

产品命令为 `exaflow_preprocess` 和 `exaflow`。对应的 CMake 目标与命令同名，数值核心与安装开发包保留 LBM3D 名称。

[安装后验证](../Examples/README.md#安装后验证)复用生产程序和独立的 T16 验证构建。[运行包构建与复用检查](../Tools/runtime_candidate.py)要求前处理关闭 `LBM_NATIVE_CASE_FIELDS`，求解和验证构建关闭 `LBM_NATIVE_AA_CHECKPOINT`，保证省略驱动时写出 V25 案例包和 HDF5 断点。试用存储格式请用独立构建。启用测试钩子后，构建目标 `exaflow` 同时生成离线 HDF5 比较工具。开发者可用 `python3 Tests/Core/verify_state_contract.py <验证构建>/Tools/verification/lbm3d_compare_state` 复测 HDF5 索引、数据损坏与块重排，构造测试文件需 h5py，并将同一版本 CPU 构建的 `exaflow_fwh_pack` 所在目录加入 `PATH`。Linux 上 T72 的 MPI 统计库由 CPU 构建目标 `lbm3d_eb_package_contract` 一并生成。

固定浸入边界的几何来源已确定为 CPU 前处理的 [AMReX EB2](../LBM3D实施任务.md#p2-ibm-eb2)。前处理写出 V25，`ReadRefinedFluidBoxes` 读取各层流体记录，`ReadEbBlocks` 读取最细层边界、梯度和输运计划。固定边界只接受 V25，早于 V25 的包须重新前处理。[GPU 反射和载荷](../Tests/IBM/eb_gpu_20261212.md)已接入，含 EB2 面片的 V25 支持 `lbm3d.surfel_density_path`。求解器继续从案例包获取几何，不在 GPU 端二次重建。

V25 案例包在发布后视为不可变。读取端以同一份广播的 `Header` 字节解析并核验 `Manifest`，仅在校验成功后将来源、格式与静态摘要交给 `CaseFiles`。延迟初始化按值保留这份小描述，独立的按路径读取接口仍检查完成标记。AA 身份沿用 EB2、各层流体记录和海绵强度的带路径校验值异或，断点仍嵌入原始头，不常驻保存整包。使用已安装的 C++ SDK 时需一并重编依赖 `LoadedCasePackage` 的调用方。

新启时，V25 初始宏场的单盒读取直接写入本层新建的 CPU FAB。超出一批时分片读取，整盒摘要与所有进程的读取状态通过后才能用该层初始化。多盒批次仍使用共享暂存。SDK 传入的已有场、海绵场、断点和 EB2 记录保持原读取路径。T15 同时检查大盒末片损坏及空秩的失败传播。

EB2 先按同一编码顺序校验并计长，再填充同步写入的一批记录。批次上限不限制单条超大记录的连续编码空间，该情况下按单条占用暂存并分段传输。每个进程仅为无序输入建立本地块排列，AMReX 布局直接使用本地槽。T70 用已有归档逐块核对长度、字节、短缓冲拒绝及旧静态身份，T83 检查损坏元数据被拒绝。

默认 CUDA 求解器要求三维 CUDA、MPI、并行 HDF5 和双精度 AMReX。独立 MPI/OpenMP 求解器的开发验证范围见[支持清单](../Docs/LBM-support.md)。场点采样使用 AMReX 的格心插值头文件，构建 AMReX 时需启用 `AMReX_PARTICLES=ON` 和 `AMReX_PARTICLES_PRECISION=DOUBLE`。既有 TGV 物理验收基于二阶平衡态构建，三阶平衡态下须重新验证。周期体积力方管已通过[三阶平衡态 T14 解析剖面检查](../Benchmarks/SquareDuct/README.md)。问题无关的数值核心采用 D3Q19、三阶平衡态、BGK 和原地 Alternating Access（AA），支持均匀体积力以及静止无滑移壁面与周期面的组合。固定 2:1 局部加密的 V25 路径用于全周期无 Surfel 场；V25 在稀疏层级的最细层支持固定 EB2 边界的反射输运，可配 y/z 开放远场、镜面对称或周期面，L0 可在开放面设置稀疏缓冲；球体物理尚未验收。求解器通过 AMReX 的 `ParallelFor`、`amrex::Gpu` 和 `MultiFab` 接口执行 GPU 计算与数据管理。

三阶平衡态采用 [Ribeiro 等《Blade-resolved and actuator line simulations of rotor wakes》式 (7)](https://doi.org/10.1016/j.compfluid.2024.106477) 在 D3Q19 的格子声速平方 `1/3` 下的展开：在原二阶式上增加 `+4.5(c·u)^3−4.5|u|²(c·u)`。初始化、碰撞、速度入口和固定密度出口共用 `Equilibrium()`。速度入口投影局部非平衡应力，密度出口按面内矩与内格残差修正速度，再按给定密度写入平衡分布。开放面与反射面交线的方向归属见[项目专项约束](../Docs/LBM-project-constraints.md)。

## 模块与数据流

新增案例参见[前处理案例接入](CoreExtensions.md#添加前处理案例)。`CaseRegistry` 绑定案例输入与初态工厂。`PreprocessInput` 负责共用的物理域、网格、边界和加密输入。应用模块按[装配顺序](CoreExtensions.md#装配应用模块)准备自己的资源。

开发只读诊断时先看[核心接口与步末观察](CoreExtensions.md)。其中列出各后端的公开头文件、链接方向、AA 读写时刻、配置与文件声明及源码树外示例。普通用户继续通过配置文件启用已有探针。

| 模块 | 职责 |
| --- | --- |
| `Solver/SingleLevelDriver.*`、`FixedHierarchyDriver.*`、`RunControl.*` | 分别导出单层和固定层级求解驱动，共用内部运行控制。固定层级递归推进子步 |
| `Application/SolverInput.*` | 读取求解器运行参数；不编入核心库 |
| `Solver/SolverParameters.H` | 核心与驱动器接收的运行参数值类型；独立案例可直接构造 |
| `Application/PackageInitialState.*` | 把单层或分层案例包的宏观初态、边界和体积力转为核心的 `CaseDefinition`，细层不重复施加 L0 缓冲层 |
| `Application/run.cpp`、`RunPlan.*`、`SurfelRunAdapter.*` | 选择网格映射，装配驱动、诊断、断点及 IBM 修正 |
| `Sampling/` | 只读观察接口、输出掩码、点位路由和 GPU 采样，独立于应用与文件格式 |
| `Output/` | 探针序列、截面、体场、曲面密度与科学文件写出 |
| `Solver/MultiRegionDriver.*` | SDK 同步独立单层状态并计算刚体相位，详见[装配边界](RegionAssembly.md) |
| `Solver/CompositeMetrics.*`、`PhysicalStateDiagnostics.*` | 供独立案例与应用层按需调用的单层物理状态指标与有效性检查、分层复合质量/动量/动能；分层采样器可直接从固定层级获取并缓存覆盖计划 |
| `Tests/Core/StateStream.*` | 仅在验证构建中向 FIFO 输出有效区分布函数存储字节，供逐位测试使用 |
| [`Preprocess/`](Preprocess/README.md) | 选择案例、构造固定网格、生成四分量初态及静态几何并写出案例包；功能边界和使用方法见专用说明 |
| `Preprocess/PreprocessGrid.*` | 读取稀疏布局作为 L0 块来源，或构造 AMReX 基础网格与矩形加密层级，并分配网格块 |
| `Preprocess/EbGeometry.*`、`EbTransport.*`、`EbAudit.*` | 从 EB2 生成流体格记录和反射输运计划并审计 |
| `Model/BoundaryConditions.H`、`BodyForce.H`、`RefinedLevelInput.H` | 边界条件和均匀体积力是前处理、案例包与求解器的共享值类型；细层临时块布局只由前处理网格构造与写包接口共用，其 rank 映射不写入案例包 |
| `Model/FixedLevelGeometry.H` | 前处理路由与案例包读写共用固定 2:1 层级的几何生成规则 |
| `Case/CaseData.H`、`SurfelData.H`、`ReflectedTransportData.H`、`EbTransportData.H` | 案例初始宏观状态、Surfel 静态几何、反射与 EB2 输运值类型，供前处理、案例包和 IBM 使用 |
| `CaseIO/CasePackage.H`、`CasePackageWriter.H`、`SurfelPackage.*`、`SurfelBoxWriter.*` | 读写案例头、网格和初态，逐层流体与静态面元仍用 V25 记录编码 |
| `CaseIO/EbPackage.*`、`EbPackageWriter.*`、`EbBlockCodec.H` | 按块编解码和分发最细层 EB2 输运数据 |
| `CaseIO/ArchiveDriver.H`、`BlockArchive.H`、`Hdf5Archive.cpp` | 管理 Parallel HDF5 驱动、分布式块归档、校验与传输批次。宏观场、强度场、AA 断点和变长记录保留各自的数据类型与提交条件 |
| `LBM3D/LBM3D.*`、`LBM3D/InitializeState.cpp` | 物理参数、网格和状态分配、案例初始化调用与宏观初态转换 |
| `Model/SpongeData.H`、`CaseIO/SpongePackage.*` | 定义贴边缓冲区、重叠强度与稀疏块布局；案例包按本次 rank 映射读取预计算强度场 |
| `Model/D3Q19.H`、`LBM3D/Equilibrium.H`、`LBM3D/Moments.H` | Surfel 静态输运计划与求解器共用的固定速度集、求解器内的平衡态和格点宏观量 |
| `LBM3D/PhysicalPopulations.H`、`PopulationStepCorrection.H` | 只读物理分布函数访问、按需宏观量计算及问题无关的单步接口修正点 |
| `LBM3D/Forcing.H` | 半步动量修正和 Guo 力项 |
| `LBM3D/AAWorkPlan.*` | 初始化时记录本地缓冲块；首次使用相应推进路径时按 Halo 依赖生成奇偶步 GPU 格点分组，后续复用 |
| [`LBM3D/AdvanceAA.cpp`](LBM3D/AdvanceAA.cpp) | AA 物理方向读写、编码、工作分组和 Halo 调度，零强度格点走常规碰撞 |
| [`LBM3D/Collision.H`](LBM3D/Collision.H) | AA 和 IBM 采样共用的格点碰撞准备、局部松弛时间及逐方向 BGK 和源项计算 |
| `LBM3D/HaloExchangePlan.cpp`、`HaloExchange.cpp`、`HaloExchange.H` | 前者从 AMReX 通信标签建立紧凑分量和 AA 依赖计划；后者执行每步的打包、主机暂存、MPI 收发及本地拷贝 |
| `LBM3D/PopulationMessages.H` | Halo 和粗细层交换共享分段规则。两者与 IBM 入射、反射路由共用同一暂存区类型，分别按 Population 和 double 分配。独立求解器持有自己的工作区。固定层级由每个 rank 的 L0 Halo 持有共享暂存，各细层 Halo 和粗细层交换按执行顺序借用。收发完成后才能复用，消息长度仍由各自计划确定。容量与记账规则见[通信暂存记账](#通信暂存记账)。 |
| `IBM/CurvedWall.*`、`WallVelocityPlan.*`、`PressurePlan.*`、`WallReturn.*` | 固定 EB2 连通采样与正则化、PGE 邻域、共享摩擦和 J 再入射。面元诊断见 `Application/EbWallOutput.cpp` |
| `LBM3D/ChannelWall.*` | 单层 x/z 周期平行板的可选 Spalding 壁面，采样与应力交换独立于 AA 碰撞。见[通道试验](../Benchmarks/ChannelWMLES/README.md) |
| `LBM3D/ReflectingBoundary.*` | 反射链接计划、AA 奇偶步的静止无滑移回弹与镜面对称反射 |
| `LBM3D/SpecularSource.H` | 对称面斜向反射的切向源格位置与开放交线归属判定；两个边界模块共用 |
| `LBM3D/OpenBoundary.*` | 局部正则化定速度入口、配矩修正定压力出口及逐面远场缺失方向重构 |
| `LBM3D/EquilibriumSponge.H`、`SpongeForceMask.H` | Type II 平衡态吸收项、参考态以及逐格 Guo 力排除掩码 |
| `LBM3D/CaseDefinition.H` | 求解器直接初始化接口，组合初始条件、边界、均匀体积力和可选稀疏缓冲强度场 |
| `LBM3D/GridLayout.H` | 必需的案例网格块与本次运行的块到 rank 映射；核心只消费已构建的网格布局 |
| `LBM3D/InitialStateWriter.H` | 将给定宏观状态或案例包初态转换为 D3Q19 平衡分布函数 |
| `Refinement/CoarseFineInterfacePlan.cpp`、`CoarseFineInterface.cpp` | 建立固定 2:1 层间壳层，协调粗步、细层半步和整步的传递及回写 |
| `Refinement/CoarseFineExchange.*`、`VolumetricTransfer.H` | 前者按实际所有权交换界面数据，后者执行 Chen 2006 逐方向守恒体积传递。暂存量随界面面积增长 |
| `Benchmarks/TGV3D/` | TGV 初始场定义、输入与调用生产程序的回归脚本 |
| `Benchmarks/SquareDuct/` | 方管初始场定义、输入与解析剖面测试脚本 |
| `Benchmarks/SquareDuctScaling/` | 复用方管定义，只测试 y 向强弱并行扩展效率 |
| `Benchmarks/Refinement/` | 两层与四层的界面、全细参考、1／2／4 卡位级及容量／纯推进验收 |
| `Benchmarks/RefinedSphere3D/` | V25 固定最细层 EB2 边界、x 向开边界及可选 y/z 开放远场的多卡数值门槛、Re=250 载荷与近壁诊断 |
| `IBM/ReflectedTransportCorrection.*`、`ReflectedPopulationGpu.*` 等 | 固定无滑移 Surfel 的反射目标输运、跨 rank 路由、AA 槽写回及体积加权质量诊断；仅挂接于固定层级的最细层，数值模型尚未物理验收；`ibm.load_interval` 按需输出流体对物体力和力矩 |
| `Benchmarks/Sphere3D/` | 球面三角剖分和 V25 单层均匀流入口／出口回归 |

源码依赖按“依赖方 → 被依赖方”表示：`Preprocess → CaseIO／Case／Model`，`CaseIO → Case／Model`，`LBM3D → Model`，`Refinement → LBM3D`，`Solver → LBM3D／Refinement`，`IBM → LBM3D／Case／Model`，`Application → Sampling／Output／Solver／LBM3D／CaseIO／IBM／Case`。构建目标中，`lbm3d_kernel` 包含独立单层数值核心，`lbm3d_solver` 提供单层驱动、运行控制和状态诊断，并公开链接内核。`lbm3d_hierarchy` 包含固定层级驱动器、复合诊断和层间接口，并依赖 `lbm3d_solver`。`lbm3d_ibm` 依赖单层核心，生产程序显式链接层级目标与案例包读取目标。

按 [SDK 依赖表](CoreExtensions.md#p0-从安装包确定依赖)选择链接目标。案例包写入和反射输运片段合并仅在前处理 SDK 中提供。单层案例链接 `LBM3D::solver`，固定层级案例链接 `LBM3D::hierarchy`。需要固定 EB2 Surfel 修正时另链接 `LBM3D::ibm` 并包含 `ReflectedTransportCorrection.H`。该实验性接口只保证构建与链接，球体物理仍待验收。

外部 CUDA 案例可用 `target_link_libraries(my_case PRIVATE LBM3D::hierarchy LBM3D::ibm)` 链接分层求解器与 Surfel 修正；`ReflectedTransportCorrection::Initialize()` 应在最细层初态建立后、首个推进步前集体调用。

`Case` 的 Surfel 和反射输运头文件只定义共享数据，磁盘读写留在 `CaseIO`；`Preprocess` 不引用数值核心。`LBM3D` 不读取案例包，也不调用 `Refinement` 或 `IBM`；固定层间接口通过不安装的 `CoarseFineStateAccess` 访问 AA 存储、设备方向数据并刷新 Halo，由 `FixedHierarchyDriver` 调度。`Application` 将案例包转换为核心的网格、初态、边界与体积力输入。

案例包读取方包含 `CasePackage.H` 并链接 `LBM3D::caseio`；前处理写入方包含 `CasePackageWriter.H` 并链接仅在 CPU 前处理构建中提供的 `LBM3D::caseio_writer`。前处理头文件路径与 OpenMP 编译要求由写入目标提供，不挂在只读的 `caseio` 目标上。例如前处理调用 `WriteCasePackage(directory, geometry, macro_field, boundary, body_force, blocking_factor, max_grid_size)`，求解器调用 `ReadCasePackage(directory)` 和 `ReadLevelInitialMacros(directory, level, macro_field)`。`CaseIO` 保存网格块与物理初态；`Application/GridMappingPlan.*` 按本次 MPI 作业分配块。

V25 前处理通过 `EbPackageWriter.H` 中的 `WriteEbBlocksWithSamples` 写出最细层静态记录。求解器通过 `EbPackage.H` 的 `ReadEbBlocks` 读取本地块，将记录移交 `ReflectedTransportCorrection` 构建奇偶步计划。

反射路径在初始化时按目标槽建立规范顺序。每个细步只交换远端质量，`RoutedMassView` 借用本地反射结果和当前相位的接收暂存，写回内核按索引读取，先加隐式前驱再按既有 FP64 路由顺序累加。自 Prepare 至 Apply 完成不得复用这两个缓冲区。Apply 同步后清除视图，奇偶步不再各自分配目标质量数组。

`SingleLevelDriver.H` 提供单层运行控制入口，外部调用方按[求解器接口迁移](CoreExtensions.md#求解器接口迁移)重新构建，`LBM3D.H` 提供状态与单步接口；两者只声明物理分布函数读取器和单步修正类型。`RunControl.H` 仅供应用运行计划与求解驱动器内部使用，不随安装包导出。单层案例可包含 `PhysicalStateDiagnostics.H`，按需集体调用 `CheckPhysicalState()` 和 `ReducePhysicalStateMetrics()`；固定层级案例可包含 `CompositeMetrics.H`，用 `CompositeStateSampler(FixedHierarchyDriver const&)` 从层级对象取得并缓存子层覆盖计划，再按需集体调用 `CheckState()` 和 `Moments()`。独立构造的层级仍可传入各层状态与对应覆盖区，或使用一次性的 `ComputeCompositeMoments()`。这些只读检查不在驱动器中强制运行；应用层决定调用时机、判据和输出。单层 `PhysicalStateMetrics::max_ma` 在已有物理矩归约中取得，MPI 最小值归约增加一个负速度平方，不新增集合调用。使用此结构体的外部程序需重新构建。调用 `MakePhysicalPopulationReader()` 并使用返回值时显式包含 `PhysicalPopulations.H`。`PopulationStepCorrection.H` 是需要理解 AA 槽位与 MPI 唯一写入规则的高级物理模块接口；普通案例只使用 `CaseDefinition`。核心向修正器的 `Prepare()` 和 `Apply()` 传入同一个全局步奇偶标记，修正器不自行推断 AA 相位，因此可以从任意步开始挂接。`Prepare()` 返回前须完成对旧状态的 GPU 读取，`Apply()` 返回前须完成槽位写入；求解器随后会覆盖旧值或启动 Halo。Halo、壁面和开边界头文件与实现同放在 `LBM3D/`，不随安装包导出；案例程序无需包含它们。

单步修正器通过 `RequiresSpongeFreeLevel()` 声明是否需要无海绵层。当前 Surfel 修正器的碰撞后采样接口没有 Type II 海绵系数，因此声明需要；核心在推进前拒绝把它与同层海绵组合。现有分层球体包仅在 L0 使用海绵，在最细层执行 Surfel 修正，因此满足该约束。若以后需要同层组合，应先扩展修正器的源项输入与数值验证。

前处理通过 `AmrMesh` 管理 L0 至最细层。整块粗化后只重建变化层的分块和映射，逐级检查父层有效块并集。海绵子块通过 `MakeSimilarDM` 按有效区匹配唯一父块，匹配不计 ghost。镜面对称面直接使用 AMReX 求交返回的父块编号，按父块归属构造 `DistributionMapping`。海绵加权分区通过 `SpongeLayout::ParentIndex` 查询父块，不再维护 `parent_boxes` 数组。使用旧版公开结构体的外部开发代码需要重新编译。

固定层级驱动器、复合指标和截面接口统一接收 `BoxArray` 表示每层子区域在父层坐标中的实际覆盖范围；单个矩形区域也用只含一个 `Box` 的 `BoxArray` 表示。

`ReadCasePackage()` 校验包版本并解析层级。V25 固定边界包包含逐层流体体积和质心记录；普通密集分层不带 Surfel。调用方可根据 `has_surfels` 读取这些记录，无需在业务代码中判断版本字符串。例如：

```cpp
#include <AMReX_DistributionMapping.H>

#include <CasePackage.H>
#include <SurfelPackage.H>

auto package = lbm3d::ReadCasePackage(directory);
if (package.has_surfels) {
  int level = 0;
  auto mapping = amrex::DistributionMapping(lbm3d::LevelBoxes(package, level));
  auto fluid_boxes =
      lbm3d::ReadRefinedFluidBoxes(directory, package, level, mapping);
}
```

应用层始终由 AMReX 按本次 MPI rank 数分配各层网格块，默认日志输出 `CASE PACKAGE mapping=weighted_sfc`，可选 `automatic`、通信感知 SFC 与背包分区。前处理 rank 归属只用于并行写包，不进入案例包。当前映射按同等 rank 容量工作；异构 GPU 的容量或算力权重尚未实现。`SurfelRunAdapter` 持有推进必需的反射修正器，并管理球体载荷采样、流体质量修正和终态面密度输出，不向通用驱动器增加问题选项。

前处理的功能、职责边界、CPU/OpenMP 构建、输入选项和案例包使用方法集中在[前处理说明](Preprocess/README.md)。它生成初始宏观场和静态几何，求解器读取案例包后独立解析黏度与停止条件。前处理各 rank 只写自己拥有的网格块；标准二进制 STL 通过 AMReX `NFilesIter` 按秩分段读取，并按本地网格需要分发 Surfel 面片及切格体积支撑平面。ASCII STL 输入会被拒绝。

前处理后端、阶段计时、写盘和内存试验保存在 [RefinedSphere3D 测试记录](../Benchmarks/RefinedSphere3D/README.md)及同目录的 JSON 记录中。历史单节点对照确定当前采用 MPI+OpenMP CPU 前处理；多节点共享文件系统和更大几何规模仍需验收。

`SingleLevelDriver::Run()` 启动单层初始化并控制步数、物理时间和壁钟时间；单层网格块须填满 `Geometry.Domain()`，构造时即检查覆盖，避免不完整的单层布局触发初态生成或分布函数分配。`FixedHierarchyDriver::Run()` 对固定层级使用同一运行控制，在一个父步内递归推进每个子层两步；L0 须填满计算域，细层可只覆盖部分区域。固定层级驱动器构造时检查无体积力、相邻层 2:1 时间步、完整八子格覆盖和父层两格守护，并要求细层 `Geometry.Domain()` 等于父层索引域的 2:1 加密，物理边界与周期性逐轴一致，使错位布局在设备分配前失败；直接构造 `CoarseFineInterface` 也执行同一几何检查。一个驱动器只运行一次，独立重算需创建新实例。`LBM3D::AdvanceOneStep()` 只推进一步，且须在初始化完成后调用；AA 奇偶步实现是求解器私有步骤。每个 `LBM3D` 实例只管理本层 AMReX level 0 的分布函数，固定层级由 `FixedHierarchyDriver` 组合。求解器的初始化回调须通过 `InitialStateWriter` 恰好填充一次：独立案例调用 `Fill()`，包启动时读取宏观场并调用 `FillFromMacroField()`；两条路径均由核心生成 D3Q19 平衡态并编码存储值。普通案例不创建整场宏观量副本。包启动时，求解器入口从 `Header` 构造各层几何与网格配置，在初始化回调中按本次映射分布式读取本 rank 的四分量宏观场；编码完成后释放该层暂存场。

`Moments` 是碰撞与诊断使用的核心内部值类型。独立案例的 `InitialStateWriter::Fill()` 回调只需返回具有 `rho`、`ux`、`uy`、`uz` 字段的宏观状态；[安装包单层示例](../Tests/PackageConsumer/main.cpp)展示了这一接口。

`LBM3D`、`SingleLevelDriver` 和 `FixedHierarchyDriver` 的构造接口都要求调用方提供 `GridLayout`。核心在构造时检查块非空、互不重叠且位于几何域内；声明覆盖整域时还检查完整覆盖。映射须为每个块指定一个当前 MPI 作业内的 rank，核心在设备分配前检查块数和 owner 范围。`FixedHierarchyDriver` 根据层级自行设定覆盖语义：L0 必须填满几何域，细层允许局部覆盖，调用方只需提供块和映射。生产入口直接使用案例包中的块及本次选定的 `DistributionMapping`；自行集成时可参考 [单层安装包示例](../Tests/PackageConsumer/main.cpp)和[固定层级示例](../Tests/PackageConsumer/hierarchy.cpp)。网格生成与 rank 分配属于调用方，核心不接收 `AmrInfo`，也不重新生成块。

求解器初始化时先在所有 rank 汇总无效初态格点数，再向调用方抛出含格点数的 C++ 异常；初始化失败的实例不能继续推进或重新初始化。生产程序入口捕获运行异常，报告出错 rank、案例包路径和原因，并通过 AMReX 终止整个 MPI 作业，避免其余 rank 停在后续集合通信。

求解器常驻一份 19 分量分布函数场和一层 ghost，不常驻整场密度或速度。每个格点在碰撞时计算 FP64 宏观量；质量、TGV 指标和最终摘要从分布函数按需归约。AA 偶步在本地反向存储碰撞结果并填充 ghost，奇步从邻居读取、向邻居位置散布，再把 ghost 中的新值送回拥有有效单元的进程。域外边界在 Halo 完成后处理：静止壁面偶步将出界链接的存储值复制到壁面 ghost，奇步将 ghost 中的值复制回有效单元的反向分量；入口／出口按当前 AA 奇偶步重构缺失的物理分布函数，并写入相应 ghost 或有效槽。完成步数决定物理方向解释，无第二份分布函数场。

单层与分层截面共用原生网格采样路径，按块排除细层覆盖和全固体格。各 rank 通过 Parallel HDF5 按所有权写入，XDMF 提供统一入口。

内核对每个格点先读齐 19 个输入，再写碰撞输出。偶步的读／写地址集合分别为 `(x,q)`／`(x,opposite(q))`；奇步分别为 `(x-c_q,opposite(q))`／`(x+c_q,q)`。由 `c_opposite(q)=-c_q` 可知每个格点两集合相同，且不同格点对同一槽位各有唯一写入者；`T10_lifecycle_contract.py` 的槽位契约和 `T11_mpi_bitwise.py` 的整场比较共同检查该假设。D3Q19 没有三轴同时非零的方向，因此紧凑 Halo 需要面和棱的数据，不需要角点分布函数。偶步后的 Halo 是反向槽位的正向 ghost 填充；奇步后的 Halo 是把已写入 ghost 的正向槽位反向散布到拥有者有效区，不能视作又一次完整 ghost 填充。

`LBM3D::MakePhysicalPopulationReader()` 返回 GPU 可用的只读读取器；读取器仅由求解器创建，调用方无需提供设备指针或 AA 相位。完成步数为偶数时从本格点的第 `q` 个存储分量读取，奇数时从上游邻居的反向分量读取；两者都由核心还原为 FP64 物理 `f_q`。读取器捕获当前 AA 奇偶状态，仅在下一次 `AdvanceOneStep()` 前有效；异步诊断应在推进前完成，之后重新获取读取器。它按需计算密度和物理速度；有力时速度采用半步动量修正 `u=(Σ_q c_q f_q+dt F/2)/ρ`。初始化时，核心相应地把案例给出的物理速度转换为存储分布函数的原始动量。碰撞平衡态与 Guo 力项均使用物理速度。诊断不分配宏观场。原始 `DistributionState()` 仅作为归约所需的存储容器，不能直接把其分量当成物理方向。

格点碰撞接口（A1–A4）以按物理方向排列的 19 个 FP64 输入为边界。`CellCollision` 先算矩，正强度海绵格点只做 Type II 修正，其他受力格点做 Guo 半步修正。正强度格点直接取分子 τ，其他格点调用一次 `EffectiveTau<Forced>(incoming, moments, cx, cy, cz, force_impulse)`，BGK 和 Guo 源项共用该值。`PopulationAfterCollision` 逐方向返回 FP64 结果，只有 AA 写回时才编码。诊断仍用物理宏观量，不套用 Type II 碰撞修正。

缺省 laminar 和零系数路径使用 `MolecularRelaxation`。正系数时 [SmagorinskyRelaxation](LBM3D/Smagorinsky.H) 按每层一格滤宽、六个二阶矩和半步力修正计算局部有效松弛时间，详见[公式和范围](TurbulencePlan.md#a51-单格闭合)及[输入](../Examples/InputNames.md)。不新增整场数组或 Halo。正系数与 Type II 海绵联用时，按格点实际强度派发，规则见[输入说明](../Examples/InputNames.md#模型和载荷)。`LBM3D::RelaxationTime()` 仍表示分子松弛时间。局部模型按编译期类型传入，不跨格读取、不修改输入、不持有 AA 槽位，也不占用 `PopulationStepCorrection`。主推进和 IBM 采样共用 `DispatchRelaxation`。读取器在主机端调用 `WithRelaxation`，将选中的模型对象传入设备端 `ReadPostCollisionCell`，原标量参数接口已变更。[`aa_double_buffer_contract.cpp`](../Tests/Core/aa_double_buffer_contract.cpp) 保留独立的 1000 步参考，并用有力和无力两组样本检查两种 AA 相位下流移、编码后的逐位一致性。

AA 主推进与碰撞后采样使用 D3Q19 编译期方向常量。常规 AA 和批处理均采用 128 线程块。不同 GPU 架构需重新核对寄存器分配、溢出及计时，见[寄存器与单步对照](../Tests/Reviews/aa_gpu_20261213.md)。

IBM 稀疏采样器使用读取器的 `ReadPostCollisionCell()` 重算整格点 BGK／Guo 碰撞后的分布函数；采样不写入求解器状态。该接口不读取额外碰撞源的系数，调用方必须保证采样格点没有海绵层等附加源。当前最细层不施加 L0 的 Type II 缓冲层，因而采样与该层的实际碰撞一致；若以后允许 Surfel 与缓冲区重叠，须同时扩展采样器与验证。

`HaloExchange` 在构造时使用 AMReX `getFB(IntVect(1), periodicity)` 获取分块交叠和进程归属，按 D3Q19 方向裁剪并缓存固定通信计划；每步交换只读取该计划并使用预分配缓冲。正向填充与反向散布共用 `Begin/Finish`，单卡本地拷贝也走该入口；MPI 缓冲只装需要的分布函数值。交换器从段和方向分别推导 AA 偶步、奇步的远端发送生产者及其补集，并在建计划时检查反向散布对同一有效格点、同一分布函数分量的写入目标不重叠；检查表与依赖区域只为本 rank 的网格块建立。网格块到 MPI rank 的分配由 AMReX 决定。

Halo 标签只保存本地 FAB 下标，借用分布函数场的 AMReX 数组表。远端下标为 -1，打包和解包只访问本地一端。场的存储与布局在交换器存活期间必须保持有效。初始化完成奇偶步依赖后，仅按序串行复制仍需保留主机段表。设备标签和分组是持久计划，资源日志的 Halo 工作区字段只计收发缓冲。

积分面与固壁面按既有顺序采样，初始化时将生产者绑定到按名称排序的归档槽位。视图只借用至提交返回。写入时按帧、面顺序对逐行校验值分块归约，每个值仍独立计算，所有行写完校验属性后才更新提交帧数。读取历史前缀时逐行验证，校验失败不得发布续算文件。

整层碰撞未分流且本进程没有海绵补丁时，若本地有多个块、每块少于 65536 格且发射组数在整型范围内，使用 AMReX 整场并行发射。修正器在碰撞前后按原顺序执行，无需为此另建整层分组表。未满足融合条件时，带修正器或本地有海绵补丁的路径使用显式分组，其他路径逐块使用 Array4。

存在远端交换且至少有两条 GPU 流时，无修正的两种 AA 相位以及[固定 EB2 层流的奇步](IBM/PARALLEL_SCHEDULE.md#奇步碰撞与同层交换)可复用同一分流路径。先碰撞远端发送所需的格点并打包，再将设备到主机的暂存与其余格点碰撞排入不同 GPU 流。`Finish` 发起非阻塞发送、等待接收并启动主机到设备的暂存；分流时，其余碰撞完成后才做本地拷贝和接收解包。未分流时，在发送投递后先排入本地拷贝，再等待接收。AA 与 Halo 共用 `AAStreamLayout`。若存在空闲接收流，且两组写入在 FAB、分量、格点上互不重叠，接收解包可与本地拷贝并行。否则两者在同一流中依次执行。串行标签使用流内顺序保证写入次序，`Finish` 返回前等待全部写入完成。计划缓存 FAB 地址，因而在其生命周期内不能重新定义对应分布函数场。AMReX 普通 `FillBoundary` 无法按该界面的实际方向裁剪分量，现保留专用交换器。当前不支持 `BL_USE_TEAM` 共享 FAB 配置，构建时会明确报错。

[SquareDuctScaling](../Benchmarks/SquareDuctScaling/README.md) 仅允许层流和解析壁面，关闭湍流模型与壁面函数。验证版通过 `run.benchmark = t16` 设置 `lbm3d.timing=1`，启用同步计时，只覆盖第 11～30 步的完整数值推进，不含初始化和输出。若运行在第 30 步前结束，求解器报错并指出计时窗未完成。强弱扩展以单卡时间为基线，报告 2、4 卡的单步时间与效率；TGV3D 承担数值回归和单卡容量测试，不做强弱扩展。求解驱动器只控制完整单步。

验证构建启用计时后，各 rank 在初始化时输出 `LBM_PROFILE_DEVICE`，记录主机、可见设备和实际选中的 GPU UUID。有反射边界计划时同时输出 `LBM_REFLECTING_PLAN`，记录本地格点数、组数和组大小，含本地无任务的 rank。

另开启 `lbm3d.mpi_profile=1` 时，每层每个 rank 输出一行 `LBM_MPI_PROFILE`，包含实际块分配、Halo 消息和字节、等待、CUDA 流耗时、层间操作、IBM 采样及反射质量路由。默认关闭。开启时用 [T74](../Tests/Core/T74_mpi_profile.py) 检查计数与收发平衡，计时对照需关闭该选项。见[指标口径及首轮实测](../Tests/Core/mpi_profile_20261212.md)和[M2 设备采样记录](../Tests/IBM/m2_sampling_20261212.md)。当前 sample_d2h_bytes 和 sample_h2d_bytes 仅统计远程采样分布函数，分别与本 rank 发送量和接收量一致。

T74 的 20 个粗步内，层 ℓ 共推进 N = 20 × 2^ℓ 步。每秩反向交换 N/2 次。最细层的 Halo 总调用数为 N，父层在限制后每两步额外刷新一次正向 Halo，总计 3N/2 次。无本地块的进程也遵循这一顺序。调用次数不等于实际发送的消息数。

纯单步计时要求 `lbm3d.metrics_interval=0`、`lbm3d.wall_time_limit_s=0` 和 `lbm3d.progress_interval>=30`。若案例包含 Surfel，`ibm.load_interval` 还必须为 0 或大于 30，避免第 11～30 步的测量窗包含诊断归约、壁钟同步或步数日志。

### 积分面采样与归档

同一采样窗口内，按配置顺序将连续同层积分面合批。每批全局面元数至多为 `INT_MAX / 32`，为八点插值的四个分量保留 MPI 计数空间。各进程按同一规则分批，包括没有本地面元的进程。

采样容量按实际分区核算。实体面使用 64 位几何字偏移，面元数上限同上，实际顶点数须在 `INT_MAX / 3` 内。积分面和实体面均先确定所有权，再将同一对端的大载荷按 16 MiB 分块。归档大小预检计入时间轴和 MPIO 用户块，仍需另留元数据及文件系统开销。

固壁的 `FWH_SHELL` 统计按 AMReX 实选网格块及三层幽灵单元，分开报告绑定标记和首帧四分量场的最大进程需求。共享工作区只计同时驻留的选块。统计不含插值表、通信、临时缓冲和内存池填充。启用资源报告时，`PROBE_CAPACITY` 按每组唯一支撑点数列出根进程接收容量，组间复用缓冲，不应相加。动态探针每组最多 65,536 点，终态按此批长流式读取。8 MiB 用于确定缓存帧数，四个 FP64 分量且每点独用八个支撑时，一帧可达 16 MiB。

探针的 `slots` 是本次运行预留的帧数。绝对粗步从 S 运行到 E，采样间隔为 d 时，最多新增 ⌊E/d⌋−⌊S/d⌋ 帧。若每 q 步保存断点，每次保存前会排空探针，任一批最多需要 ⌈q/d⌉ 帧。预留取这些上界与原批长的最小值，组批和写出时机不变。无采样到期时仍校验点表并创建输出。

采样数组和原生回放窗口按确定的长度使用 AMReX 精确分配。变长几何包先按目标进程计数，再沿相同路由填充，避免向量默认预留增长空间。工作区在使用期间保留已达到的容量。

在资源日志中，`FWH_SHELL` 单列绑定时的锁页标记区。固定壁先绑定并释放标记区，再分配穿透面的接收缓冲。`SAMPLING_CAPACITY` 记录采样数组预检的逐项最大值、所属进程和作业合计（`job_*`，超出有符号 64 位时为 −1）。主机合计含锁页子集。逐进程的 `LBM_OUTPUT_STORAGE` 沿用普通主机、锁页、设备三列分列口径。各数组采用按需分配，CUDA 设备和锁页向量逐个按 AMReX Arena 对齐，已绑定数组按实际容量。作业合计不能替代单卡和单节点容量判断。

启用 `log.resource_usage` 时，`COMBINED_CAPACITY` 沿用布局、绑定前、初始化和推进结束四个阶段。`LBM_PHASE_CAPACITY` 在后三个阶段分进程列出求解器已知容量和采样计划。后者包含绑定临时区。先按进程合计，再分别求主机、锁页和设备峰值。主机总量已包含锁页，不叠加 Arena 预留量。初始化后求解器容量包含各层流体体积修正表的实际设备容量。`LBM_PAYLOAD` 用 `fluid_plan_device_bytes` 单列该表的有效字节数，已计入 `ibm_device_bytes`，不再累加。

`LBM_OUTPUT_CAPACITY` 在首帧、每种 AA 奇偶性首次周期断点、推进结束及周期缓冲释放后复核已知数组。网格平面和体场共享回读，曲面计入其帧与共享表，周期缓冲按实际保留容量计一次。单次网格和曲面快照依次释放，分别记录写出时的容量。这些检查在关闭日志时仍执行。它们是对已分配数组的补充核对，未覆盖独立探针、FW-H 全部暂态、HDF5 内部缓存和驱动开销，不代表整机实测峰值。

科学场首次建表与双向网格编号交换在通信前协调可捕获的本地异常。断点头和发布标记共用失败处理，依次发布可选的 `ProbeSegments`、`Header` 和 `Complete`。同步 MPIO 关闭、文件持久化、延迟发布的原有顺序保持不变。

常驻数据按所有者合计，合批探针只计一份设备缓存，顺序排空的接收区取各自峰值。几何首写和恢复只计一个临时列峰值。普通固壁共用工作区，联合区域各自保留帧。普通入口计入 AA 选中格和掩码偏移，联合入口先检查公共下限，首次采样和切换数据源时再按实际入口复核。可选质心缓存只使用必需帧以外的余量。初检按专用显存总量，瞬时余量不足仅提示，首帧分配前按当时可用空间及本进程可复用的池空间复核。上述估算不含借用的求解器场、通信内部暂存、全部控制对象和运行时开销。实际进程驻留量、内存池使用量与保留量另见 `LBM_RESOURCE`。

探针按请求的字段检查写出值是否有限，密度还必须为正。发现异常后，各进程统一报告点编号、步号、字段和受影响的文件，停止发布本批数据，不推进已确认的断点前缀。正常采样不改变插值顺序、输出列或采样时刻。

逐面检查支撑点，建表时按所有者和格点合并读取请求，保留每个插值项的权重与次序。预检和运行共用批次路由。每个进程将本地请求直接填入对应的接收段，发送区只保存其他进程请求的格点。多进程每批交换一次 FP64 数据，单进程跳过该交换。当前流的设备拷贝完成后才读取主机数据。Output 按原面序保存密度、三分量速度和压力脉动三个连续区间，下一次采样可复用原工作区。写出与历史恢复共用相同字段布局，校验仍按面元和原分量顺序计算。

### 预检与运行的职责

探针与积分面按同一分区一次生成点位网格。Application 通过 `Sampling/PointLayout.H` 准备各组，设备批次与归集细节由采样模块处理。两个计划绑定完成后即可释放临时网格描述。观察器持有跨组串行复用的探针缓冲，固壁缓存预算由 Sampling 在首帧统一分配。

表面采样返回的行视图仅在 Frame 调用期间有效。Output 按进程复用一个可容纳最大本地面的字段缓冲区。每面数据传输返回后即可复用，空行也按原面序参与集体操作。逐帧写入与按批提交的界限见[表面采样协议](SurfaceSampling.md)。协议中“后续 P6”是当时的规划，离线回放现已独立交付。安装与运行见[FW-H 使用说明](../Docs/FWH-install.md)，历史任务和交付记录见[声学归档](../Docs/Archive/README.md#采样与声学)。

内部 `CaseInput` 在一次启动中保存通过校验的原始 Header 和固定层几何。运行计划接管几何，断点预检对同一份原始字节核对身份。需要写断点的根进程保留编码后的元数据，其余临时头在分配 AA 之前释放。SDK 继续用 `ReadCasePackage`，不要求外部持有启动状态。案例目录在读取和运行期间必须保持不变。新写出的案例包和断点 Header 在发布前预留 AMReX 广播所需的结尾字节，超限时拒绝发布。

`ReadRunConfig` 汇总本次运行的 `RunConfig`，其中 `PartitionOptions` 由 `GridMappingPlan` 用于请求 AMReX 分区。`RunPlan` 确定映射、停止条件和断点计划，`CheckpointPlan` 校验续算元数据和输出路径。预检和实际运行共用这些检查，按需准备几何掩码与探针归属（`PreparedDiagnostics`）。预检到此结束，不创建推进对象。只有正式运行才建立 `RunSession`，由诊断和断点写入对象维护采样进度及已保存步号。完整 AA 载荷的校验仍在各进程读入所属数据块时进行。

## 存储精度

默认使用 `fMultiFab`，以 FP32 存储 `g_q=f_q-w_q`；`w_q` 为全局静止平衡态（ρ₀=1、u=0）的 D3Q19 权重。初始化、碰撞、层间传输、边界和 IBM 生成物理 `f_q` 后，只在写回存储槽时编码为 FP32 偏差；Halo 直接搬运已编码的 `g_q`。读取时还原为 FP64，宏观量、平衡态、碰撞和诊断归约始终使用 FP64。二阶平衡态构建的混合精度已通过 Re=1600 TGV 与公开 DNS 的常规标量精度检查，详见 [TGV 测试说明](../Benchmarks/TGV3D/TESTS.md)；当前三阶平衡态尚未重做该物理验收。`-DLBM_DISTRIBUTION_FP32=OFF` 保留供历史复现或专项调查。

## 构建与运行

```sh
cmake -S . -B build/lbm3d -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_PREFIX_PATH=/path/to/amrex-3d
cmake --build build/lbm3d --parallel 4
```

上述 CUDA/MPI 构建只生成求解器。运行 T15／T11／T09 或 SquareDuctScaling 前，在单独的验证构建目录设置 `-DLBM_ENABLE_TEST_HOOKS=ON`；脚本使用 CPU 前处理和 GPU 求解器两个独立构建的可执行程序，不执行编译。

## 数据代次

0.2.0 仅接受下表所列项目数据。不得按文件扩展名、字段相似性或缺省值猜测版本。底层 MPIO 文件仍保留 512 字节用户块，根属性 `exaflow_mpio` 必须为 uint8 标量 2。独立旧文件也不能用修复工具重新封装。

| 对象 | 现行约定 |
| --- | --- |
| 案例包 | 默认 V25，块归档身份 LBM3D_HDF5_2。试用 VisMF 案例第二版，规则场身份 LBM3D_VISMF_2，其余记录仍用 MPIO |
| AA 与统计 | 默认 HDF5 V3、试用 IFAB V2，均为 storage=2。联合断点第三版，独立通道统计 CHANNEL_AA2 |
| 采样 | 探针目录 LBM3D_PROBES_V2。FW-H 生产数据 EXAFLOW_FWH_V2，生成端 exaflow-0.2.0，计算进程 FWH2 |
| 科学场 | 单帧和序列 HDF5 布局分别为 4、5。Plotfile 与 CGNS 保留标准格式，发布清单 EXAFLOW_VOLUME_2 |
| SDK | 使用 0.2.0 的头、库和 CMake 包重新编译。AA 状态回调统一使用 WritePackedState 和 ReadStateViews，视图只在回调内有效 |

原始 STL、网格加密输入、测点配置与独立物理参考仍是输入。文件代次不改变数值模型、单位、浮点顺序或 AMReX 的标准数据格式。旧制品保留供原版本复现。

## V25 算例包与单层逐面边界

单层、分层和 EB2 包默认共用 `LBM3D_CASE_V25`。只接受同版本的 `Complete`、`Header` 和 `Manifest`。历史分片包须重新生成。清单绑定包头、层数、EB2、海绵、分层算法标识、各归档的 Identity、EB2 的 EbWork、成对发布的 EbRoutes 和 EbSamples，以及已生成的 SurfaceSupportV2/Identity。前处理关闭所有归档并写入清单后发布 Complete。SDK 回调提供的归档也须通过本代 Identity 及 MPIO 标记检查，EbRoutes 和 EbSamples 表头必须绑定本包的 EB2 及对应的最细层流体归档。求解在分区前检查元数据和归档文件是否非空，实际读取时按所有权校验各块。

包头依次写入版本、`dimensionless`、六个边界类型、体积力和三个布尔标志（逐面状态、分层、EB2）。随后是一个共享状态或六个逐面状态，每行 `rho ux uy uz`，面序为 x、y、z 各轴的低端和高端。有 EB2 时写重建参数。其后为海绵区域数（0～6）和相应记录，再写物理域、分块参数、AMReX BoxArray、必须为零的映射占位和可选分层数据。逐面状态仅用于无海绵的单层均匀流，EB2 要求分层。初始场独立保存在 InitialMacros。详见[六面边界](../Examples/InputNames.md#六面边界)。

- `SlipWall` 编码 6，与 `Symmetry` 共用镜面输运和面缓存。两者与静止半格回弹可以位于同一轴的不同端。
- 速度入口和密度出口限制在同一轴，可与对面远场配对。在普通面及仅与镜面相交的格点上，速度入口用本格已到达分布重构，密度出口读取本格沿面到达的九个分布及同一 FAB 内侧一格的物理分布。与无滑移面相交时保留回弹链接，只外推其他缺失入域方向。
- 与远场相交时保留已知方向和有反射源的链接。每个缺失方向由它跨越的开放面提供平衡分布；同时跨越两面时取两值算术平均。入口或出口在这种交线处的未指定宏观量取相邻远场值，若接触两个远场则取它们的算术平均。这是离散交线规则，非均匀来流仍须检查物理敏感性。
- [T23](../Tests/Core/T23_face_boundaries.py) 覆盖逐面案例的 1、2、10 步和 1/2/4 rank。分布式读取、原地 AA 存储和按面划分任务的方式保持不变。

## 原生开发案例与并行案例包

CPU 前处理的[案例注册表](Preprocess/CaseRegistry.cpp)常驻 `uniform`、`assembly` 和 `fixed_stl` 三个用户配置入口，后两者复用原生 `case.kind=uniform` 初态。默认另编入 `channel_wmles`、`tgv`、`square_duct` 和 `sphere_static` 四个开发案例。用 `-DLBM_BUILD_BENCHMARK_CASES=OFF` 可省去这四个案例。安装模板分组见[用户手册](../Examples/README.md)。

`case.kind=sphere_static` 从必填的 `surface.stl_file` 读取闭合单体三角面，基于 EB2 生成 V25 静态边界与最细层反射目标计划。可选的 `sphere.radius`、球心与 `sphere.subdivisions` 仅服务球体回归及尾流初态；输入还可指定初始速度及 x 向入口／出口设置；要求 `refinement.layout_file` 提供多层稀疏矩形块。包可用不同 rank 数重新映射。T33 检查分布式写读和几何，T34 检查 0／1／2／10 粗步的整场逐位一致。

均匀场前处理按[六面边界](../Examples/InputNames.md#六面边界)分别给定 x 低端入口速度和 x 高端出口密度。核心直接 API 对应 `BoundaryCondition::VelocityInlet` 与 `BoundaryCondition::DensityOutlet`；案例包仍以整数 2／3 编码。两种边界各有一种实现。局部正则化定速度入口给定三分量速度，用局部质量和法向动量关系确定密度，按[正则化方法](https://pubmed.ncbi.nlm.nih.gov/18643191/)重构 19 个分布函数。配矩修正定压力出口用格子状态方程 `p = ρ/3` 固定压力，输入目标密度，在内格速度上加入面内质量、面内动量与一个内格非平衡标量的修正，重建 19 个平衡分布。具体公式和适用限制见[出口稳定性与声反射](../Benchmarks/CurvedWMLES/outlet.md)。该条件仍反射声波，大压差可直接引起启动越限。与 y/z 开放侧面相交的格点只补齐缺失方向，不额外强制局部宏观量。`T24_open_boundary.py` 检查 AA 奇偶步、多卡逐位一致、瞬态边界宏观量和长步数混合边界稳定性；球体的同类边界通过 V25 分层包使用，物理精度仍需单独验收。

AA 奇偶相位下，物理 `(格点,q)` 到存储槽的映射均一一对应。入口在首次写回前读完本格 14 个已知方向，不取 5 个缺失的入域槽。密度出口在首次写回前读取本格 9 个法向速度分量为零的方向以及相邻内格的 19 个方向。相邻内格和边界格使用互不相交的物理槽。两条路径都无需另存整场分布函数。

缓冲区由前处理的 `sponge.<axis>_<min|max>.thickness_cells` 与各面 `maximum_strength` 定义。每个启用面必须显式填写厚度；未填写或设为 0 的面关闭，六面缓冲须写齐六个厚度。厚度没有程序默认值，最大强度缺省为 0.15；参数修改后须重新生成 V25 包。普通周期和静止壁面案例不使用缓冲层。

设置 `case.boundary_y=far_field` 和／或 `case.boundary_z=far_field`，并将相应 `geometry.is_periodic` 分量设为 0，可启用成对开放侧面；单层包写 V25。球体案例使用 `sphere.boundary_y=far_field` 和 `sphere.boundary_z=far_field` 开放 y/z 四面、`geometry.is_periodic=0 0 0`，写 V25 稀疏包。侧面仅将流移后缺失的入域方向设为给定远场 `ρ₀,u∞` 的平衡态，保留其余方向；相交的开放面由单独的交线步骤按同一规则补齐。该方法属于[平衡态边界重建](https://www.sciencedirect.com/science/article/pii/S0045793014002461)，不是特征无反射条件。侧面缓冲按各面厚度配置。`lbm3d_far_field_response` 在 x 周期的网格上用真正的 y 面稀疏强度块，检查匹配远场参考态保持不变、改变参考密度后受影响截面产生响应，并检查负强度被拒绝。波反射、侧面距离和球体载荷对结果的影响仍需物理验收。直接使用核心 API 时，应成对设置 `definition.boundary.lo[1]` 与 `hi[1]` 为 `BoundaryCondition::FarField`（z 面对应索引 2），设置 `reference_velocity`／`reference_density` 作为远场参考，并将相应 `Geometry` 轴设为非周期。

密度出口与无滑移交线均依赖同一 FAB 的内格。与无滑移壁相交处沿用 [Guo–Zheng–Shi 非平衡态外推](https://cpb.iphy.ac.cn/en/article/doi/10.1088/1009-1963/11/4/310)，仅补未回弹的缺失方向。沿用速度入口与密度出口共同的布局约束， x 域至少需要三格，且接触 x 开放面的 FAB 沿 x 至少需要两格；前处理写包、读包和核心构造均检查这一布局。y/z 远场只填入域方向，允许法向仅一格的 FAB；整轴至少两格，使两侧面位于不同格点，不要求中间另留内格。两格厚远场轴及其与 x 入口／出口的组合由混合边界案例包回归覆盖。[单格厚网格回归](../Tests/Core/boundary_thin_blocks_20261210.json)覆盖 1／2／4 rank 的 AA 奇偶步。

均匀场案例可将任一轴设为 `case.boundary_x/y/z=symmetry`，并将对应 `geometry.is_periodic` 设为 0。两侧均使用[镜面反射](https://discovery.ucl.ac.uk/1460218/1/schiller_thesis_lb.pdf#page=90)：穿壁方向只反转法向速度分量，切向分量不变，代表理想滑移／对称面，不表示有限滑移长度。对称面的四个斜向出射分量沿壁面输运，跨网格块时使用仅占界面面积的四分量面缓存；同一出射方向穿过两个反射面时执行双法向反射，与回弹等价。可与周期面和无滑移面组合。单层案例可将 x 速度入口／密度出口及 y/z 开放远场与其他轴的对称面组合。仅与对称面相交的 x 开放面在镜面反射后按该面的入口正则化或定密度出口矩重构处理。若同时处于 y/z 开放面，则按开放面交线规则只填缺失方向。其余开放／反射交线由反射源格是否存在决定方向归属；三面角点不强制逐格满足入口宏观量。固定分层 Surfel 案例可设置 `sphere.boundary_y=symmetry` 和 `sphere.boundary_z=symmetry` 和 `geometry.is_periodic=0 0 0`，生成 V25 包；`sphere.boundary_y=far_field` 和 `sphere.boundary_z=far_field` 与它互斥。分层路径用 `T61_side_far_field_sphere.py --side-symmetry` 检查 0／1／2／10 粗步的 1／2／4 卡全层逐位一致，见[记录](../Tests/IBM/eb_gpu_20261212.md)。`T13_wall_boundary.py` 检查链接、质量、均匀切向流及 1／2／3／4 rank 整场逐位一致，见[记录](../Tests/Core/symmetry_open_wall_links_20261210.json)；`T19_mixed_boundary_package.py` 检查 V25 前处理包、均匀流、远场／无滑移交线静止场不变量与 1／2／4 rank 整场逐字节一致，见[记录](../Tests/Core/mixed_boundary_package_20261210.json)。

边界类型与轴向配对规则由 `BoundaryConditions.H` 统一定义，前处理写包、读包和核心构造均执行同一检查；案例包版本及分层适用范围仍由案例包层检查。`HaloExchange` 只处理网格块间与周期数据；每步 Halo 完成后，`ReflectingBoundary` 先处理无滑移／对称链接，`OpenBoundary` 再处理入口、出口、远场及交线的剩余链接。反射格点、分布函数块和镜面面缓存索引按触边块合并为本地计划。`OpenBoundary` 初始化时只为接触开放面的本地网格块建立面与交线计划，逐步调用不对内部块检查边界面或提交内核。无滑移回弹按源格处理；对称反射按目标格读取面缓存，同一出射方向穿过两个反射面时按双法向反射处理。两个边界模块不互相调用；它们共用 `BoundaryConditions` 和内部纯几何函数 `FindSpecularSource`，由后者统一判定交线处反射源格是否存在。`LBM3D::ApplyNonperiodicBoundaries` 在 Halo 完成后统一调用两种边界模块，并在边界写入提交后同步；镜面缓存通信由 `ReflectingBoundary` 在内部完成。边界参数在写包、读包及核心构造入口校验，不留到 GPU 边界内核中处理。[边界模块回归记录](../Tests/Core/boundary_module_review_20261210.json)包含 T13、T15、T19、T24 和两种 T61 配置的结果及原始记录位置。[模块命名与依赖回归](../Tests/Core/boundary_module_independence_20261210.json)记录此前模块拆分阶段的 143 组整场逐位对照；本轮对称面斜向输运修正使用 T21 周期镜像参照单独验收。

镜面反射的 D3Q19 方向由 `d3q19::SpecularDirection(normal_axis, q)` 定义，例如 x 法向上的方向 1 映射为方向 2。`d3q19::specular_directions` 与 `d3q19::outgoing_face_directions` 在编译期生成，反射模块直接读取六面的常量表；编译期检查三轴所有 19 个方向均有保持权重的双向镜像，以及每面的一条法向和四条切向出射方向。

边界类型与参考态仅依赖 `BoundaryConditions.H`；依赖 AMReX 网格类型的域宽和块厚度检查位于 `BoundaryGridValidation.H`。直接使用核心 API 时，可在构造求解器前调用 `BoundaryDomainValid(definition.boundary, geometry.Domain())` 和 `BoundaryLayoutValid(definition.boundary, geometry.Domain(), layout.boxes)`；写包、读包和核心构造也执行相同检查。

`BodyForce.H` 的 `BodyForceFinite(force)` 与 `BodyForceZero(force)` 是前处理、案例包和核心共用的值判断；例如 `BodyForceZero(BodyForce{})` 为真。单层包在写入和读取 Header 时均拒绝非有限体积力及开放边界与非零体积力的组合；直接构造核心时也执行相同检查，`T10_lifecycle_contract.py` 覆盖该失败路径。

L0 缓冲层参考 [Xu 与 Sagaut 的 Type II 吸收项，式 (24)～(26)](https://arxiv.org/html/1203.6350v1)：保持物理 BGK 松弛时间 `τ` 不变，令 `β=dt χ`、`n=m=1/2`，先从原始矩 `ρ_raw,j_raw` 求 `ρ*=(ρ_raw+βρ∞/2)/(1+β/2)` 与 `j*=(j_raw+βj∞/2)/(1+β/2)`，再逐方向计算 `f_post=f+ω(feq(ρ*,u*)−f)+β[feq(ρ∞,u∞)−feq(ρ*,u*)]`，其中 `ω=1/τ`。海绵强度为正的格点跳过 Guo 力：初态编码、碰撞与宏观量读取均不包含半步冲量，碰撞也不计算 Guo 源项；强度为零的格点按通常体积力路径计算。这是固定的计算规则，保留逐格互斥回归，不再例行进行加／不加 Guo 的性能对照。当前开放边界仍不能与均匀体积力同时使用。案例包适配层以入口速度和出口密度设置海绵参考态。源码沿用三阶平衡态；论文的稳定性数值及声波表现不能直接用于本项目 D3Q19／三阶平衡态。

`β` 沿缓冲层从内缘向外缘按二次剖面增大，剖面是本项目选择，并非照搬论文式 (34)。各面的最大强度缺省为 `0.15`，`0` 厚度关闭该面。Type II 在缓冲层改变质量和动量，属于数值吸收源；球体载荷与出口距离敏感性仍须验收。

缓冲格点在 BGK 碰撞外逐方向计算远场与局部平衡态之差。V25 案例包可定义六个贴计算域外边界的矩形缓冲层，仅在对应面为开放边界时启用，各面分别设置 L0 厚度和最大强度。同一轴两端的厚度之和须小于该轴 L0 格数；不同轴的缓冲层可在棱和角重叠。前处理按 L0 格点计算 `β(x)=min(sqrt(sum_r β_r(x)^2), max_{r:x∈r} β_max,r)`，并只在受影响格点保存一分量 FP64 稀疏强度场 `SpongeStrength`。所有区域共用入口速度与出口密度给出的远场参考态。每个面的强度从内缘向外边界按二次剖面增加。分层包写入时要求每个海绵区与第一层加密区至少隔一个 L0 格点，因而最细层 Surfel 支撑不会进入缓冲区；`T61_side_far_field_sphere.py --sparse-sponge` 检查越界包被拒绝。求解器按稀疏块与普通格点预先拆分 AA 任务，普通格点仍执行无吸收项的碰撞内核；强度场不参与 MPI halo 交换。V25 的缓冲强度由案例包确定，运行输入不再设置 `lbm3d.*sponge_strength`。稀疏强度场增加受影响格点和任务计划的常驻内存；[D96 四卡对照](../Benchmarks/RefinedSphere3D/v17_re300_d96_legacy_vs_faces_20261210.json)记录了近似相同的单步时间，但六面方案覆盖格点约为旧 x 向方案的 2.64 倍；这支持更大覆盖范围下的同等运行成本，不构成严格的等规模加速结论。

核心接收 `CaseDefinition::sponge_strength` 稀疏强度场及其 `sponge_reference` 远场参考态。应用层直接读取 V25 案例包的预计算 L0 稀疏场，并显式把包内出口密度、入口速度作为共同参考态传给核心；细层不重复应用。求解驱动器和 `SolverParameters` 不承载缓冲参数。强度场须由互不重叠的格心块组成，单分量、无 ghost，系数有限且非负；分布函数网格块也须为格心类型，核心在构造和初始化时检查。读取包头时只用各面的定义校验并重建稀疏布局；运行对象不再保留面定义。直接使用核心 API 时，参考态由案例单独指定，不从边界条件推断。当前 V25 案例包写入仍要求 x 速度入口／压力出口；x 周期、仅 y/z 开放面缓冲可通过直接核心 API 提供，尚不能由前处理包保存。`PhysicalPopulationReader::ReadMoments` 与质量、截面输出读取的是存储分布函数的矩（仅非海绵格点在有力时含 Guo 半步修正）；Type II 的 `ρ*、u*` 只在海绵格点碰撞时由原始矩和局部强度临时计算，不作为常驻宏观场，也不由该读取接口返回。

V25 的包头确定稀疏布局，`SpongeStrength` 文件提供实际计算系数。读取时不逐点从包头重算剖面，因此两个文件须作为同一完整案例包管理，不应混用不同案例的系数文件。

独立案例可先构造设备可访问的单分量稀疏 `MultiFab`，设置 `definition.sponge_strength = sparse_coefficients` 和 `definition.sponge_reference = SpongeReferenceState{rho_inf, {ux_inf, uy_inf, uz_inf}}`，再用 `SingleLevelDriver(parameters, lbm3d::PhysicsParameters{}, std::move(definition), geometry, std::move(layout))` 启动。每个强度块须完整落在一个本地分布函数块内，块到 rank 的映射也须相同；所有 MPI rank 均须提供该场及相同的参考态，即使本 rank 没有缓冲格点；求解器持有该场的共享指针，运行期间不得修改系数；没有缓冲时所有 rank 均保持该指针为空。核心在初始化时用一次集体规约检查场是否一致提供、系数是否合法，以及初态是否有效。

直接指定的海绵参考态要求正的有限密度，以及模长小于 `0.3` 的有限格子速度；速度界限与开放边界的给定来流一致，不能保证演化后的流场始终满足低马赫目标。

验证构建以 1／2／4 rank 运行 `lbm3d_equilibrium_sponge_response Tests/Core/inputs_equilibrium_sponge_response`，检查均匀场 Type II 递推、Guo 逐格排除、非均匀场响应、波反射衰减和稀疏／全域零填充系数场的 AA 存储逐位一致；`lbm3d_sponge_force_exclusion` 检查有力周期场中零强度与无海绵逐位相同、正强度格点无力。`lbm3d_far_field_response` 与 `lbm3d_multiface_sponge_response` 检查远场及多面响应；T62 和 T24 检查案例包的多 rank AA 一致性与开边界稳定性。`lbm3d_equilibrium_sponge_response`、`lbm3d_far_field_response` 与 `lbm3d_oblique_sponge_response` 可追加 `test.smagorinsky_cs=0.16`，对无缓冲与有缓冲组同时启用 LES。排力测试还以非均匀剪切区分正强度分子路径与零强度 LES 路径。这些固定工况回归不等于频率相关反射率或球体物理验收。

声波测试还输出 `SPONGE_WAVE_SAMPLE`，记录同一截面上 0～30 步的右行入射量及 80～110 步的左行返回量。`python3 Benchmarks/Sphere3D/T63_sponge_reflection_spectrum.py <测试日志> <结果.json>` 对两个 31 点时间窗做相同的 Hann 窗与离散傅里叶变换，报告各频率的返回／入射幅值比和两侧谱幅值。有均匀背景流时，报告分别以 `c_s+u_x` 和 `c_s-u_x` 换算入射、返回波长。默认只在该频点入射幅值达到脉冲入射谱峰值的 1% 时报告比值，其余频点保留原始幅值并将比值设为空；此筛选仅表示脉冲是否激励该频点，不是物理合格阈值。`T64_sponge_wave_sensitivity.py` 对正入射脉冲扫描缓冲厚度、脉冲宽度和背景流；`T65_oblique_sponge_sensitivity.py` 用加倍周期域参照扫描 45° 模态的厚度和强度，并对 0°、约 26.6°、45° 三种名义角度做 1／2／4 rank 对照，详见[测试说明](../Benchmarks/Sphere3D/README.md)。这些都是有限窗诊断；频率分辨的多角度与六面反射率、球体远场距离仍需独立测量。方法参考 [Xu 与 Sagaut 的平面声波／脉冲测试](https://arxiv.org/html/1203.6350v1)及[特征波分解的边界反射测量](https://onlinelibrary.wiley.com/doi/full/10.1002/fld.5160)，不直接套用其模型或阈值。

斜入射频谱诊断可运行 `T66_oblique_sponge_spectrum.py`。该脚本默认观测 220 步，可用 `--last-step 440` 或 `880` 延长时间窗；频谱工况使用更长的周期参照域，避免参照波绕回探针。[参照域复核](../Benchmarks/Sphere3D/v17_oblique_reference_window_20261210.json)发现旧 128 格参照域污染 220 步记录。[880 步诊断](../Benchmarks/Sphere3D/v17_oblique_long_window_20261210.json)另记录最后 50 步峰值比例，显示斜入射返回波仍在振荡；单个末点幅值不足以判断衰减完成。有限窗比值不是宽频反射率验收。

V25 保存固定嵌套、逐级 2:1 的局部加密层级。`refinement.n_levels` 包含粗层，例如 4 表示 L0～L3；`refinement.level1.parent_boxes` 指定 L0 上由 L1 覆盖的闭区间，下一层的坐标则属于其直接父层。每个子区距父层有效区域至少两父格。前处理按层生成并验证四分量宏观初态，使用并行 HDF5 写 `InitialMacros`、`InitialMacros_1` 等目录，全部完成后才写 `Header` 和 `Complete`。每层只保存网格块；求解器按本次 MPI rank 数建立映射并分布式读取。无固定边界的分层模式目前只用于全周期、零体积力、无 Surfel 的静态矩形子区；不支持运行中重网格化，也不把层级网格与 AMReX 内建 AMR 时间推进混用。四层 TGV 的精度与补丁尺寸关系见[加密验收说明](../Benchmarks/Refinement/README.md)。

V25 沿用逐层初态和网格块，每层保存流体格体积和质心，最细层按块保存 EB2 边界和反射目标计划；本次映射可与前处理映射不同。固定边界支撑和 AA 写回目标须留在最细有效区内，体积力为零。短程结构与位级检查见[联合契约](../Benchmarks/RefinedSphere3D/README.md)，不等于球体物理验收。

V25 在最细层按源格和 D3Q19 方向保存多次反射路线。GPU 从碰撞后分布函数和邻居梯度重构出发支撑上的输运量，并按 AA 相位归并到唯一写入槽。面元质心密度仅供显示。详见[反射方法](IBM/METHOD.md)和[EB10–13 验证](../Tests/IBM/eb_delivery_20261212.md)。

固定 2:1 界面统一采用 [Chen 2006 体积重构](Refinement/METHOD.md)，无需配置开关，原有案例输入和包格式不变。仅用界面壳双侧邻格计算中心差分，再去掉沿离散速度的分量。静止方向、无可用梯度处和至少两面邻接细区的粗格均匀拆分。未使用正性限幅，陡梯度工况需核对最小分布函数。旧版本的续算会改变后续界面传递，比较两个版本时应从同一初态重新推进。参见[切换验证](../Benchmarks/Refinement/chen_2006.md)。

每层常驻一份 AA 分布函数和一层 ghost；`FixedHierarchyDriver` 从各细层网格块粗化得到父层覆盖区域，不要求调用方重复提供；每个 L0 步推进第 ℓ 层 `2^ℓ` 步，完成后对未被下层覆盖的单元做体积加权复合诊断。复合动量和动能与单层诊断一样使用半步力修正后的物理速度；`lbm3d_composite_force_contract` 检查有力双层初态的复合口径。`CoarseFineExchange` 根据实际所有权把跨界方向按相邻 rank 合并，半步与整步均只传递所需的编码分布函数。首子步快照直接送到限制合并或缺口重入所需的界面块。粗层快照按存储方向裁剪供体范围；有位移的限制合并复用同一套收发缓冲，无位移写回调用 AMReX ParallelCopy。见 [M4 实测](../Benchmarks/Refinement/m4_20261213.md)和[后续分区对照](../Benchmarks/Refinement/m45_20261213.md)。`CoarseFineInterface` 只在界面壳暂存出射与入射方向，按八个细体积的逐方向物理分布函数拆分／合并；细层虚拟外壳只流移，碰撞仍仅在有效细格执行。分层生产入口支持复合标量诊断、终态复合宏观截面和按统一计时窗口执行的粗步纯推进计时；启用 `lbm3d.timing=1` 时须满足上述纯单步计时配置。紧凑整场摘要仍只用于单层入口；验证构建的分层 FIFO 按需输出各层有效区 19 分量，供测试脚本在内存中比较，不保存整场文件。补丁自身不设通用格数下限：父层两格边距是算法条件；Surfel 路线另需满足最细层支撑留边。实际补丁厚度及关注区域到界面的距离须按局部特征尺度、界面误差和载荷收敛选择。四层 16³ 补丁未通过 TGV 密度精度门槛，历史二阶构建的 64³ 无力全周期 TGV 已与全细 512³ 参考对照；该精度结果不能外推到当前三阶构建、开边界或 Surfel 球体。

默认构建的 `exaflow_preprocess` 根据案例输入，在所有 MPI rank 上用 HDF5 并行写出四分量 FP64 `InitialMacros`（顺序为密度、三维速度）；V25 `Header` 保存物理范围、网格块、网格分块参数、固定的 `dimensionless` 单位约定、边界、体积力；所有数据和包头写完后，以同目录重命名发布 `Complete` 标记。求解器只从案例包取得网格与几何，不再要求包内 `inputs` 文件。`case.kind=uniform` 始终可用：`case.rho/ux/uy/uz` 指定密度与速度（默认 1、0、0、0），可选的 `case.force_x/y/z` 指定均匀体积力；`case.boundary_x/y/z` 逐轴选择 `periodic`（默认）、`no_slip_wall` 或 `symmetry`，并与 `geometry.is_periodic` 核对。求解器程序选择本次运行映射，读取各 rank 的宏观初态，从运行输入读取黏度，再将物理设置、显式网格配置与内存初态回调交给求解驱动器。例如：

```sh
mpiexec -n 2 build-preprocess-cpu/lbm3d_preprocess_contract \
  Benchmarks/TGV3D/inputs_smoke_64 case.kind=tgv package.path=/shared/tgv-case
mpiexec -n 4 build/lbm3d/lbm3d_solver_contract \
  package.path=/shared/tgv-case physics.nu=0.06 max_step=100 amrex.the_arena_init_size=0
```

自定义前处理案例调用 `InitialMacroWriter::Fill` 时，逐格回调由本 rank 的多个 OpenMP 主机线程共享调用；回调应只读、线程安全、对同一格点返回确定结果，并声明 `noexcept`。接口在编译期检查只读调用和 `noexcept`，避免异常越过 OpenMP 并行区域。

用 `surface.eb_subdivisions=2/4/8` 选择每轴几何分辨率，默认 4。更改后须重新生成包。EB2 小格处理和输运守恒检查各自固定，旧切割容差不再使用。

固定 STL 的普通反射和曲壁 WMLES 共用普通 V25 反射块。旧研究包含曲面采样或保护表时，需使用原始 STL、布局和配置重新前处理，移除旧曲面选项。普通反射保留逐源正性限幅、载荷与力矩计算，见[并行步序](IBM/PARALLEL_SCHEDULE.md)。

TGV、方管案例脚本先调用前处理程序生成临时包，再调用同一个 `exaflow`；脚本不运行 CMake。求解器的可选运行诊断为 `lbm3d.metrics_interval`（在线密度、动能与正性）、单层的 `lbm3d.field_summary=1`（最终 23 个紧凑字段摘要），以及 `lbm3d.sample_plane_path` 配合 `lbm3d.sample_plane_axis` 和单层的 `lbm3d.sample_plane_index` 或分层必需的物理坐标 `lbm3d.sample_plane_position`（最终宏观场截面）；截面位置会在推进前按案例几何校验。`lbm3d.sample_points_input/output` 可读取 CSV 中的物理坐标，按 65,536 点一批输出终态稀疏宏观量并保持输入顺序，分层时取最细有效层；输入与输出必须指向不同文件。验证构建启用 `-DLBM_ENABLE_TEST_HOOKS=ON` 后，另可使用 `lbm3d.timing=1`（第 11～30 步计时）和 `LBM_FIELD_FIFO`（向 FIFO 输出有效区 19 个存储分量，仅用于逐字节测试）。通用诊断的调度与输出集中在应用层 `RunDiagnostics`，只读状态归约由 Solver 提供；Surfel 修正器及其专项输出由 `SurfelRunAdapter` 管理，求解驱动器与数值核心不解析案例种类。生产构建默认关闭测试钩子。

固定分层 Surfel 包可另设 `lbm3d.surfel_density_path=surface`，在终态并行输出可由 ParaView 打开的 EB2 面片及面元质心密度 `rho`。各 rank 并行写同一个 HDF5 文件。密度由附近完整流体格点在面元质心处直接加权线性重构。只有显式请求时才分配表面附近的临时单分量场。此输出要求用当前前处理器重新生成含 `SurfelFacets` 的案例包；不输出逐面片载荷或独立压力列。

固定探针可按组配置；各组独立指定点表、输出文件、字段和间隔，字段仅支持 `rho ux uy uz`，不提供压力选项。例如：

```text
lbm3d.probe_groups = density velocity
lbm3d.probe.density.input = density_points.csv
lbm3d.probe.density.output = density_series.csv
lbm3d.probe.density.fields = rho
lbm3d.probe.density.interval_steps = 2
lbm3d.probe.velocity.input = velocity_points.csv
lbm3d.probe.velocity.output = velocity_series.csv
lbm3d.probe.velocity.fields = ux uy uz
lbm3d.probe.velocity.interval_steps = 1
```

所有组在完整 L0 粗步结束、层间同步后采样；`interval_steps=N` 表示每 N 个粗步一次，细层独占组也不在子步中途输出。每组点表为 `x,y,z` CSV，最多 65,536 点；启动时绑定到最细有效层，运行中不重新定位。输出列为 `coarse_step,time,point,x,y,z,level,level_step,i,j,k` 加按配置顺序选择的字段；`level_step=coarse_step × 2^level`。每组最多缓冲 64 个采样时刻，按全组约 8 MiB 的值预算确定批长。各组依次复用同一观察器的主机收发缓冲。根 rank 依据启动时记录的点序直接读取本批有效值，写入独立的 `<output>.partial`，成功结束后发布。启动时检查探针、点采样及两张截面的输出路径，避免覆盖任一输入或其他输出。默认按请求坐标做格心三线性插值，非零权重的支撑格须是同层完整流体格。显式选择 `cell` 时取所在格的宏观量，拒绝全固体格，切格取该格的流体宏观量。每个 rank 只为自己有探针的块建立采样任务。同一粗步到期的组在原地 AA 再次写入前共用一次读完等待，无本地探针的 rank 仍参与到期的数据汇集。纯推进计时 `lbm3d.timing=1` 不与探针输出同时开启。

单组同样设置 `lbm3d.probe_groups` 并声明一个组。原生 `lbm3d.probe_series_*` 入口已移除。用户配置采用[具名探针组](../Examples/InputNames.md)，CSV 统一读取 `coarse_step`。

需要两张末态截面时，第二张使用 `lbm3d.sample_plane2_path`、`lbm3d.sample_plane2_axis`，并指定单层的 `lbm3d.sample_plane2_index` 或分层的 `lbm3d.sample_plane2_position`；两张均从同一末态分布函数读取瞬时宏观量。小球案例的 `--export-center-plane` 同时输出球心 `x-z` 与 `x-y` 截面，后者可观察沿 `y` 方向的非轴对称流场。示例：`lbm3d.sample_plane2_path=center_z lbm3d.sample_plane2_axis=2 lbm3d.sample_plane2_position=96`。

启用稀疏采样时，根 rank 在初态读取前逐行检查 CSV 格式和坐标范围，不常驻一份预检点集；终态按实际网格层级定位并采样。

各 rank 只读取当前映射下属于自己的网格块。`FillFromMacroField` 将四分量宏观量转换为 AA 初始分布函数。CPU 直接借用主机 FAB，CUDA 在设备上逐块暂存，一次只保留一个块。两种后端都要求主机输入 `MultiFab` 在调用返回前保持有效且不变。

前处理不保存块到 rank 的归属；现行各版本包头的原映射字段固定写零，求解器按本次 MPI rank 数建立映射。设置 `package.mapping_detail=1` 时，I/O rank 从已生成的映射直接输出 `CASE_MAPPING`，逐层列出各 rank 的块数、格点数和升序块 ID。关闭时不建立日志索引，开启时每块暂存一个整数并逐行输出，不收集硬件信息。含旧式 rank 映射的案例包在读取时会要求重新前处理；同一个案例包可在不同 rank 数下运行。`exaflow` 不链接 TGV 或方管案例代码，运行机器上的所有 rank 都需要访问同一案例包目录。

案例包是初态输入，时间步从 0 开始；它不承担 Restart。早于 V25 的包须用当前前处理程序重新生成。运行时须通过 `max_step`、`stop_time` 或 `lbm3d.wall_time_limit_s` 设置停止条件；前处理不会把步数写入案例包。黏度由求解器运行输入确定，不保存在案例包中；网格块划分取自案例包，运行时只可改变块到 rank 的映射。`InitialMacros` 是案例输入文件，不是数值测试的全场诊断输出。

启动时默认读取案例包初态。指定 `restart.path` 可从[精确断点](#并行读写与续算)恢复。

CPU 前处理默认启用 AMReX DenseBins，用于 STL 候选分组和表面采样障碍格索引。两项可以分别用 `-DLBM_STL_DENSE_BINS=OFF` 和 `-DLBM_SUPPORT_DENSE_BINS=OFF` 关闭。已有构建目录保留 CMake 缓存值。如需将旧目录切换到新默认值，重新配置时加上 `-DLBM_STL_DENSE_BINS=ON -DLBM_SUPPORT_DENSE_BINS=ON`，再增量构建。分箱的适用条件和自动回退见[空间查询审计](../Docs/spatial-query-audit.md)。

外部案例使用与其 AMReX 后端相匹配的安装前缀。以下示例链接单层 CUDA 求解器。

```cmake
find_package(LBM3D 0.2.0 EXACT CONFIG REQUIRED)
include(AMReXTargetHelpers)
add_executable(my_case main.cpp)
target_link_libraries(my_case PRIVATE LBM3D::solver)
setup_target_for_cuda_compilation(my_case)
```

`lbm3d_lifecycle_contract`、`lbm3d_halo_exchange_contract`、`lbm3d_wall_boundary_contract` 和 `lbm3d_final_state_contract` 是独立的验证目标，关闭 TGV 案例构建后仍可显式构建；对应脚本与 16³ 输入位于 `Tests/Core`。紧凑 Halo 验证命令：

```sh
cmake --build build/lbm3d --target lbm3d_halo_exchange_contract
python3 Tests/Core/T18_halo_exchange.py \
  build/lbm3d/lbm3d_halo_exchange_contract /path/to/new-halo-run
```

T18 检查 16³ 全周期网格的全部 D3Q19 正向 ghost 读址与 AA 反向有效区写回，并核对 rank 0 的本地、发送和接收值数恰好等于跨块读址所需值数；还逐格核对奇偶步的远端发送生产者和其余碰撞区。测试覆盖 1／2／3／4 rank 的面、棱跨块链接和跨 rank 链接。D3Q19 不访问三轴角点。

初始化与运行控制使用 `T10_lifecycle_contract.py` 验证。GPU 工作站上可指定第二张卡，额外检查一个 rank 在初始化时失败后整个 MPI 作业能及时报错退出：

```sh
cmake --build build/lbm3d --target lbm3d_lifecycle_contract
python3 Tests/Core/T10_lifecycle_contract.py \
  build/lbm3d/lbm3d_lifecycle_contract /path/to/new-lifecycle-run \
  --gpu 0 --second-gpu 1
```

壁面验证命令：

```sh
cmake --build build/lbm3d --target lbm3d_wall_boundary_contract
python3 Tests/Core/T13_wall_boundary.py \
  build/lbm3d/lbm3d_wall_boundary_contract /path/to/new-wall-run
cmake --build build/lbm3d --target lbm3d_symmetry_mirror_contract
python3 Tests/Core/T21_symmetry_mirror.py \
  build/lbm3d/lbm3d_symmetry_mirror_contract /path/to/new-mirror-run
```

该脚本检查无滑移、对称以及两者混合的壁面组合，分别用 1／2／3／4 卡推进 11 步；核对无滑移与法向反射链接、质量、均匀切向流和第 1／2／10／11 步有效区 19 个存储分量的整场逐字节一致。斜向对称输运另由 `T21_symmetry_mirror.py` 对周期镜像参照逐方向检查，包含单格薄域、无本地对称面块的 rank，以及非均匀场的 x 入口／出口、y 远场与 z 对称面的交线和三面角点，结果见[记录](../Tests/Core/symmetry_mirror_20261210.json)。字段通过 FIFO 流式比较，不写全场文件。前处理包入口另用以下命令验证：

```sh
python3 Tests/Core/T19_mixed_boundary_package.py \
  build-preprocess-cpu/lbm3d_preprocess_contract build/lbm3d/lbm3d_solver_contract \
  /path/to/new-symmetry-package-run
```

例如在均匀场输入中设置 `geometry.is_periodic = 1 1 0` 和 `case.boundary_z = symmetry`，即 x/y 周期、z 两面镜面对称；改为 `geometry.is_periodic = 0 1 0` 且加 `case.boundary_x = inlet_outlet`，可检验 x 速度入口／密度出口与 z 对称面的组合。数值精度仍须按具体物理问题验收。

配置案例时须同时提供 LBM3D 安装位置和构建求解器时使用的 AMReX。安装包导出公开头文件、求解器与案例包静态库，以及求解器当前构建的分布函数存储精度编译定义；不包含输入解析适配层与 TGV 案例。包配置会拒绝精度或后端不匹配的 AMReX。

`Tests/PackageConsumer` 是源码树外的最小求解器案例及前处理案例，并在两种后端下分别链接导出的 `LBM3D::caseio`。单层样例用单块 `GridLayout` 检查没有本地网格块的 rank；两层样例用多块布局检查安装后的 `FixedHierarchyDriver` 与复合质量，并运行跨 rank Halo 路径。安装后单独配置、构建并运行：

```sh
cmake -S Tests/PackageConsumer -B /path/to/consumer-build \
  -DLBM3D_DIR=/path/to/lbm3d-install/lib/cmake/LBM3D \
  -DAMReX_DIR=/path/to/amrex/lib/cmake/AMReX \
  -DCMAKE_CXX_COMPILER=/path/to/c++ \
  -DCMAKE_CUDA_COMPILER=/path/to/nvcc -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build /path/to/consumer-build
ctest --test-dir /path/to/consumer-build --output-on-failure
```

`70` 是当前 V100 工作站的架构值，其他 GPU 须改用对应架构。在本工作站，CMake 使用 `/usr/bin/c++`，AMReX 的 `MPI::MPI_CXX` 依赖提供系统 Open MPI 头文件和链接选项；不要把 `CMAKE_CXX_COMPILER` 设为 `mpicxx` 后再让 NVCC 单独编译 CUDA 源文件。安装包求解器示例直接设置 `SolverParameters` 的黏度和最大步数，初始化静止宏观场并检查两个 AA 步的全局质量；稀疏缓冲示例直接给 `CaseDefinition` 传入单分量强度场，检查首个偶步只有指定格点的 AA 存储改变；前处理示例从初始宏观场写出并重新读取 V25 案例包。它们均独立于生产程序入口。

构建目录默认启用混合精度。AMReX 仍须为双精度；已有构建目录会保留 CMake 缓存值，运行前应检查 `LBM_DISTRIBUTION_FP32=ON`。GPU 工作站使用系统 `/usr/bin/mpicxx` 构建的三维 CUDA AMReX，并用同一套系统 Open MPI 链接 LBM3D；该 MPI 未启用 CUDA 支持。

前处理输入需要与案例边界配置相符的三轴 `geometry.is_periodic` 和三向等距网格。所有长度、时间、密度、速度、运动黏度和力密度均采用同一套无量纲标度；数值约定 `dt=dx`，格点传播速度为 1。求解器运行时必须显式给出无量纲 `physics.nu`，不存在空气物性默认值。方管案例另需 `duct.force_y`。求解器启动时另给 `max_step`、`stop_time` 或正值 `lbm3d.wall_time_limit_s` 至少一种停止条件。`max_step=0` 可只执行初始化；`stop_time` 在完成某一步且该步物理时间达到目标时停止。`lbm3d.wall_time_limit_s` 默认为 0，此时不执行壁钟规约；生产构建也可显式启用壁钟停止，启用后在第 1 步及以后每 4 步同步检查一次，最多多完成 3 步。`lbm3d.progress_interval` 仅控制问题无关的步数日志间隔，默认 100。

求解器检查网格间距、松弛时间、力密度，以及初始物理分布函数和密度的有限性与正性；状态读取接口须在 `InitData()` 后使用。运行结束时，求解器程序总会检查有效区分布函数及宏观量有限，且分布函数和密度均为正；在线标量诊断仍由 `lbm3d.metrics_interval` 按需开启。求解驱动器不计算全局质量。案例可按需在所有 MPI rank 共同调用 `LBM3D::TotalMass()`，返回本层所有有效格点的 `∑ρΔV`；固定层级的复合质量还须排除被细层覆盖的父格，由 `ComputeCompositeMoments()` 计算。TGV 初始场使用 `tgv.U0`。当前体积力限于恒定均匀力密度；x-low 均匀速度入口、x-high 固定密度出口可与 y/z 周期面、镜面对称面或成对开放远场面组合，开边界物理精度尚未验收。入口校验的 `|u|<0.3` 是格子速度输入界限；项目目标 `Ma<0.3` 还需检查流场最大局部速度与 D3Q19 声速 `1/√3` 的比值。网格保持静态。[体场输出](ScientificOutputDesign.md#格式边界)默认采用 HDF5/XDMF，也可选择 AMReX Plotfile 或构建时启用的 CGNS。

[格子质量、开放面收支与 IBM 缺失体积、质量、动量](LBM3D/MassReduction.H)按整个案例分区求和，使用 AMReX `ParallelDescriptor::Communicator()`。所有进程按相同顺序参与，即使本地为空或正在子通信域内进行诊断。这里的全域指 AMReX 初始化时的进程集合。[状态诊断与复合指标](Solver/MetricReduction.H)按当前 `ParallelContext::CommunicatorSub()` 归约。只有两者覆盖同一案例时才能将结果合并为流体质量。

单层 `ReducePhysicalStateMetrics()` 按当前通信域内的有效格点数计算密度和动能均值，不计幽灵格。没有本地块的进程仍参与归约。若整个通信域都没有有效格点，则返回默认指标，`valid_cells` 为零，`Valid()` 为假。复合指标还要排除被细层覆盖的格点。若排除后整个通信域都没有样本，`CompositeStateSampler::Moments()` 和 `ComputeCompositeMoments()` 同样返回默认指标，`Valid()` 为假。

取内法向 `n`、`s_q = c_q·n` 和入口速度 `U`。入口用 `ρ = ∑(1−s_q) f_q / (1−U·n)` 求密度。对 `s_q ≤ 0` 的已知方向，求 `Π = ∑(1−s_q)(f_q−f_q^eq) c_q c_qᵀ`。出域残差计两次，对应反向分布对二阶矩的相同贡献。各方向写回 `f_q^eq(ρ,U) + 4.5 w_q (c_q c_qᵀ−I/3):Π`。推导依据、适用窗口和剩余风险见[速度越限专项](../Benchmarks/CurvedWMLES/velocity_limit.md)。

FP32 存储会带来量化误差；边界宏观量按同一容差检查。开放边界的反射率和球体载荷仍需专项物理验收。`sponge.<face>.thickness_cells=0` 或省略该项会关闭相应缓冲层，六面全关闭时案例包没有缓冲强度场。

## 运行计划与输出

前处理启动时读取 `PreprocessConfig`，网格生成后再按实际域检查缓冲区域。求解端的 `RunConfig` 将模型、映射、断点、诊断和载荷请求集中为只读输入。`RunPlan` 保存本次布局与采样计划，`RunSession` 管理诊断、断点、Surfel 修正以及正式执行才构造的驱动器。`SolverParameters::PlanStop` 使用与时间推进相同的 `step * dt` 比较，统一计算最早确定性终步。两种驱动器的 `Run()` 返回 `max_steps`、`simulation_time` 或 `wall_time`。

共用参考状态先按原有组合限制校验，再展开到六面。分层速度入口与密度出口的奇数步跨块链接在限制后刷新 Halo 时受保护，避免用邻块未重构的存储值覆盖边界值。用 [T83](../Tests/Core/T83_package_contract.py) 检查斜向入口、不可达终止时间、旧版本拒绝和 V25 数据误混装。

[RunPlan](Application/RunPlan.cpp) 供预检和直接求解共用。先验证数值限制和模型组合，解析诊断输出和可达断点步号，再按本次 MPI 进程数选择分区，按需读取本地 EB2 掩码，完成探针定位。正式运行沿用规划所得的布局和点位归属。只有执行阶段构造单层或固定层级驱动器。应用层在初始化、粗步完成和终态回调中统一调度输出，诊断对象在其引用的求解器之前析构。预检不写求解结果，不能代替实际读入和写入时的校验。

普通配置输出每进程最大 AA 存储与单层主机宏观初态暂存。可用 [资源统计](../Examples/InputNames.md#资源统计前处理和求解均可选) 排查各阶段资源使用。T76 的 `result.json` 增加 `summary`，五类发送载荷只计发送端，按独立计时窗口给出粗步中位数。T77 的 `summary.json` 分驱动列出保存、恢复的中位和最慢时间、有效载荷吞吐、文件数与进程峰值 RSS。读取对应第 1 步的有效字节数。各层读取时间之和不代表端到端恢复耗时。

## 并行读写与续算

固定边界包默认采用 V25，存储布局单独标为 `LBM3D_HDF5_2`。每个初态、缓冲、EB2、流体或面片归档包含 `Blocks.h5` 与 `Identity`。后者记录布局、数据集名、块数、总字节数与索引摘要。所有归档成功关闭、摘要及包头写完后才发布 `Complete`。`Manifest` 首行末尾须有 `storage=mpio`。封包和读包时检查块归档的 MPIO 身份。构包期间单块读取仅在 `MPI_COMM_SELF` 上打开目标归档，无需等待 `Complete`。

- `Values` 按 FAB 的分量顺序保存 FP64 有效区，`Boxes` 按全局块号存放三维闭区间下界与上界。`Records` 按字节保存现有变长几何和输运记录，保留原编码和字节序限制。
- `Index` 每行六个 uint64，依次为全局块号加一、零、字节偏移、长度、FNV-1a 数据摘要及行摘要。各 rank 仅读写所持有的行。传输按最多 1024 块和 32 MiB 分批，超大单块分批传输，编解码另需单块暂存。空 rank 参与集体调用。
- 默认路径要求 V25 和 Parallel HDF5。已有 历史分片包和其他旧格式按[迁移步骤](../Examples/README.md#升级旧算例包)处理。

### 试用 AMReX VisMF 规则场案例包

在独立 CPU 前处理构建目录配置 `-DLBM_NATIVE_CASE_FIELDS=ON`。省略 `io.hdf5_driver` 时生成 `LBM3D_CASE_VISMF_2`。显式配置 `auto` 或 `mpio`，或者关闭构建选项，仍生成 V25。新程序按包版本读取两种格式。旧程序不能读取新格式。保留原包和对应断点，切换写出方式请另选目录。

- 新清单首行以 `storage=vismf records=mpio` 结束。各层 `InitialMacros`、`InitialMacros_层号` 和稀疏 `SpongeStrength` 直接交给 AMReX VisMF。每个目录含 `Data_H`、一个或多个 `Data_D_*` 和绑定块号、长度、原始字节摘要的 `Identity`。EB2、流体、面元及表面支撑等变长记录继续使用同步 MPIO。
- 保存本机 FP64 有效格，不保存 ghost。读写端需有相同浮点描述。保留原始块序，回读可以更换进程数和归属。单个 FAB 有效载荷最多 256 MiB。遇到超限时减小最大块尺寸。预检的 `field_archive_lower_bytes` 只计载荷，文本索引长度为 `unknown`。归档校验按 64 KiB 分段，元数据随全局块数增长，仍需容纳当前层的本地场。
- 写完后同步文件和目录，逐块回读校验，再排他发布 `Complete`。读包预检核对元数据、偏移和文件长度，实际读入时核对各块载荷。小算例可用 `python3 Tests/Preprocess/compare_native_fields.py 案例包目录` 校验单个原生包，按全局块序输出各规则场的 SHA-256 摘要。规则场回归保留摘要即可，无需另写对照包。
- 断点仍绑定原案例头和静态数据身份。续算应指向写出断点时使用的案例包。不能用重新封装的另一种格式替换原包。

### 续算示例

按[配置手册](../Examples/InputNames.md)准备两段计算。假定当前目录已有案例包 `case`，输出目录 `state_50`、`state_100` 尚不存在。

```sh
cat > first.inputs <<'EOF'
package.directory = case
fluid.kinematic_viscosity = 0.0048
run.max_steps = 100
checkpoint.prefix = state
checkpoint.interval = 50
EOF
cat > resume.inputs <<'EOF'
package.directory = case
fluid.kinematic_viscosity = 0.0048
run.max_steps = 150
restart.path = state_100
run.mapping = weighted_sfc
EOF
mpirun -np 2 exaflow --config first.inputs
mpirun -np 4 exaflow --config resume.inputs
```

多 GPU 须按机器设置每进程可见的 GPU。应用层在启动时统一读取分区模式、四项权重和详细日志开关，配置检查与正式运行使用相同的分区逻辑。省略 `run.mapping` 时使用 `weighted_sfc`，四项额外成本默认均为 1。无反射面的案例包无需 `EbWork`，有反射面时只在对应层读取该表计算分区成本。显式指定 `automatic` 可恢复原默认分区，由 AMReX 直接分配，不接受 `run.mapping_weights`。

求解器当前按 MPI rank 分区，`DistributionMapping.node_size` 省略或设为 `0`，显式传入非零值会在分区前报错。普通 MPI 分区可跨节点运行。[多节点扩展验证](../LBM3D实施任务.md#多节点扩展验证)沿用默认分区。

**按 rank 限制 AA 存储**。在求解配置中设置 `run.population_budget_mib = 16384`，表示每个 rank 至多使用 16 GiB 存放 AA 分布函数。示例值需要按设备和工作量调整。常规求解与 `--check-config` 走同一检查，预检使用与正式作业相同的 rank 数、绑定和分区配置。未指定上限时，普通用户配置仍会由 I/O 进程根据已有映射统计存储量，不为估算增加通信。开发接口为 `lbm3d.population_budget_mib`。

设块的有效边长分别为 nx、ny、nz。默认 FP32 偏差存储时，每块按 `(nx+2)(ny+2)(nz+2) × 19 × 4` 字节累计。每层都计算完整有效区及每个块独立的 ghost，覆盖粗格仍占存储。开启预算时，I/O rank 逐层按实际归属累加，每层广播一个整数报告是否超限。最后输出 `CASE_MAPPING_MEMORY max_population_bytes=… budget_bytes=…`。超限时在分布函数分配前报告 rank 和层号，不自动换分区。可增加 rank 数后按默认分区重做预检。

此预算只约束分布函数数据本身。它不包括内存对齐、Arena 预留、Halo、层间暂存、稀疏几何与诊断，不能保证整项作业不发生 OOM。多 rank 共用一块 GPU 时需在各 rank 之间划分预算。默认精度的单层与两层检查见 [T81](../Tests/Core/T81_population_budget.py)。

加权分区只在 I/O rank 建立逐块代价向量，并调用 AMReX 划分块。固定 Surfel 案例最细层仍通过 CaseIO 的 `ReadEbWork(directory, package, consume)` 逐行校验和累加几何代价。应用层先通知所有 rank 是否成功，失败时发送错误文本，成功时只广播最终的块归属表（每块一个 `int`）。各 rank 保留 AMReX 所需的全局块映射，非 I/O rank 无需建立逐块代价向量和分区排序临时表。单层 SFC 和背包分区仍按已有 FAB 内存占用进行 rank 排序，此步骤只涉及进程数规模的信息。

#### 通信暂存记账

`LBM_STORAGE` 按持有者记录交换暂存。固定层级在 L0 的 `halo_device_bytes`、`halo_pinned_bytes` 中各计一次。细层的这两项和各层的 `interface_device_buffer_bytes`、`interface_pinned_buffer_bytes` 均为零。界面场和计划仍按层单独统计。借用期间工作区须保持有效，前一阶段的 MPI 请求和设备访问结束后，下一阶段才能覆盖对应数据。

对同一工作区，设各阶段最大发送和接收容量分别为 S、R 字节。主机锁页收发区分离，`halo_per_space` 和 `exchange_per_space` 按各自持有的锁页收发容量之和记账。设备区在发送数据复制到主机后可供接收复用，设备容量为 `max(S, R)`。独立 Halo 的 D3Q19 收发成对，锁页容量等于设备容量的两倍。分层交换允许方向峰值不同。[T81](../Tests/Core/T81_population_budget.py) 还用各层 Halo 计划的实际通信量核对容量下限。单进程或没有远端交换的进程无需通信暂存。这些暂存均不计入 AA 分布函数预算。

#### locality_sfc

配置 `run.mapping = locality_sfc` 时，单进程在完成分区输入校验后直接接管全部块。多进程时，I/O rank 在求解启动的 CPU 阶段按层调用 AMReX SFC，比较六种坐标顺序和 rank 循环移位。以原轴序、按格数切分且不重排 rank 的 SFC 为参照，逐层限制单 rank 的格数、加权工作量、反射源、到达路线和带 ghost 格数峰值。这个参照与 `automatic` 可能不同，工作量沿用 `run.mapping_weights`。显存预算仍按实际分区检查。

评分使用相邻块接触格数与反射密度、2:1 父子重叠格数，以及固定单域透声积分面按归档 rank 分层抽样的八格支撑。反射层额外比较加权切分，并在约束内逐块尝试一次向依赖更强的 rank 移动。只广播最终归属，案例包不保存 rank 信息。EB2 包使用必备的 `EbRoutes` 表时，再进行一次受限移块，只接受奇偶步合计跨 rank 反射路由数严格下降且综合评分改善的移动。路由数来自真实路径。有跨块路由时按 `EbSamples`，最后一次扫描按同格同方向的请求 rank 并集核算梯度和奇步隐式前驱。只允许奇偶步合计采样量严格下降、反射路由量不增加、综合评分改善的移动。层间、Halo 和积分面仍使用几何估计，未预测硬件延迟。

#### 静态分区的专项验证

按[默认分区原则](../Docs/LBM-project-constraints.md#默认分区)开展版本对照，先核对案例包、权重和实际块归属，改变进程数后还须比较实际场数据。[T76](../Tests/Core/T76_d96_mapping.py) 使用 `--default-mapping-only`，不传分区或权重参数，不校准权重。省略此选项会进入历史多分区流程。Linux 单机可加 `--bind-local-core`，选核方式与 [T16](../Benchmarks/SquareDuctScaling/README.md#分区与绑核诊断) 相同。

对已核实的 T72 五层 D96 包，分配四张独占 GPU，使用开启测试钩子的构建和新的输出目录。先运行一次分秩剖析，再关闭剖析独立计时三次。每次预热 10 步，计时 20 步。检查四次运行的实际块归属和绑核一致，核对五层步号和终止时间。

```bash
python3 -B Tests/Core/T76_d96_mapping.py "$TEST/lbm3d_solver_contract" \
  "$D96/np4/package" "$OUT/t76" --default-mapping-only --bind-local-core
```

自选布局可加 `--profile-only 层数`，只作诊断。该模式同样须加 `--default-mapping-only`。

`static_cut` 按实际块归属复用包内 `EbRoutes` 和 `EbSamples`，输出偶、奇相位跨进程发送槽数和一对 AA 子步的远程字节数。只统计反射路由与采样，不含 Halo 和跨层通信。`summary` 分开记录整个剖析窗口内三类发送量及最大发送进程负载。比较候选时同时看最慢进程步时、峰值存储与实际数据交换量。统计只在测试端执行，不在求解循环中建表。

#### 其他分区与断点

多层 `weighted_sfc` 使用 AMReX 加权分段并关闭各层独立的负载重排序，以减少粗细层间的远程交换。单层也使用 AMReX 加权 SFC，分段后按负载排序。[历史记录](../Benchmarks/Refinement/m45_20261213.md)仅供追溯。开发接口用 `lbm3d.mapping` 和 `lbm3d.mapping_weights`，其余断点键与配置文件相同。默认不保存，纯计时禁止读写断点。每层通过并行 HDF5 写一个包含数据和索引的文件。开启后在同步的整粗步保存各层有效区 19 个原始 AA 存储分量，保持偏差编码、精度及奇偶相位。奇数步另存物理边界上位于本块有效区外的入射槽。粗细限制可能改变开放边界外推用的内层值，恢复时在 Halo 重建之后回填这些槽。普通 ghost 和界面暂存不入档。探针和载荷历史分段保留。启用探针时，应用在断点发布前汇集并刷新各组的 CSV 缓存，在 `ProbeSegments` 记录有效前缀。该清单独立于 AA 恢复状态，不改变断点格式。恢复操作见[用户输入说明](../Examples/InputNames.md)。

`Header` 绑定案例包头、静态几何及缓冲数据标识、黏度、格式、步号和各层时间尺度。`Complete` 最后发布并绑定头与各层索引。需保留原案例包，支持更换 rank 数和块归属，禁止改变分块和时间步。写入失败应从前一次完整目录恢复，文件系统故障下不保证断电持久性。

### 并行 HDF5 断点

求解器从所选 AMReX 继承 HDF5 支持。使用与系统 MPI 匹配的并行 HDF5，配置 AMReX 时开启 `AMReX_HDF5`，保持已有三维 CUDA/MPI 和双精度选项，使用独立安装前缀。构建示例如下，路径变量指向独立源码或安装目录，`70` 对应 V100。

```sh
export HDF5_ROOT=/path/to/parallel-hdf5
cmake -S "$AMREX_SRC" -B build-amrex-h5 -DCMAKE_INSTALL_PREFIX="$PWD/amrex-h5" \
  -DAMReX_SPACEDIM=3 -DAMReX_MPI=ON -DAMReX_GPU_BACKEND=CUDA \
  -DAMReX_PRECISION=DOUBLE -DAMReX_HDF5=ON -DAMReX_FORTRAN=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_BUILD_TYPE=Release
cmake --build build-amrex-h5 --target install
cmake -S . -B build-lbm-h5 -DAMReX_DIR="$PWD/amrex-h5/lib/cmake/AMReX" \
  -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_BUILD_TYPE=Release
cmake --build build-lbm-h5 --target lbm3d
```

默认构建的断点使用 Parallel HDF5 的同步 MPIO 驱动。各进程在主线程进入 HDF5，存储层不要求 MPI 多线程并发调用。删除旧配置中的 `checkpoint.format`。二进制 STL 仍由各秩按记录区间独立读取。

升级后按[重新前处理步骤](../Examples/README.md#升级旧算例包)在新路径生成案例及断点。旧程序的转存结果不能直接用于新版恢复。

数值语义与容器版本分别校验。预检、运行记录和断点模型行在 `nu` 后按实际边界依次写入 `inlet=local_regularized_velocity` 和 `outlet=moment_corrected_pressure`。每项独立判断，未使用的闭合不加标识。仅在读取同算法断点时兼容整套旧拼写 `inlet=regularized_v1`、`outlet=moment_v2`，校验原始头和完成标记后按正式名称续写。新旧混写、缺项或其他算法均拒绝恢复。跨算法时须用原构建续算或从 V25 案例包初态重算。分层断点的模型行记录 `coarse_fine=chen2006_v1`，缺失或不匹配时拒绝精确续算。不得仅改写头文件宣称兼容。默认构建的单层和分层均只读取 HDF5 V3 断点。MPI 进程数和分区方案不属于数值兼容性标识。

断点要求显式的模型身份和适用的滤宽、壁面常数、反射算法。格式为 `LBM3D_RESTART_HDF5_3`。每层 `AA_<层号>/State.h5` 内含两个一维数据集。`/AA` 按原始精度保留每个块的有效区与奇步入射槽。`/Index` 每块占连续六个 uint64，依次为全局块号加一、保留零、逻辑字节偏移、字节数、数据摘要、前五项摘要。偏移相对 `/AA` 起点。每层索引行摘要做按位异或归约，结果随驱动、步号、层时钟和案例标识写入目录 `Header`，由 `Complete` 绑定。所有文件刷新和关闭成功后才发布。容器版本不兼容的旧断点须重新生成。案例包布局标记 `LBM3D_HDF5_2` 独立于断点版本。

各 rank 遍历 AMReX 本地块号，写入时通过前缀和分配数据区，读取时按当前归属选择索引行，再按原始偏移排序。索引每批最多 1024 行。连续范围合并，每个 AA 批次最多 32 MiB 或 1024 块，超大块分段。另需一个块的编解码内存、GPU 暂存和恢复时本地奇步边界槽。新增索引暂存随本地块数增长。AMReX 自身的全局网格元数据和目录头仍需单独计入。预检核对头和驱动，实际读入时校验各层索引及原始数据。

| `checkpoint.hdf5_driver` | 设置 `checkpoint.prefix` 后的写出行为 |
| --- | --- |
| 省略 | 继承 `io.hdf5_driver`。两项都省略时使用 MPIO。 |
| `auto` 或 `mpio` | 使用 MPIO，覆盖全局写出设置。 |

`LBM_CHECKPOINT_DRIVER` 的 `requested` 记录显式值或 `inherit`，实际写出记录 `driver=mpio`。普通断点头首行末尾须有 `mpio storage=2`。历史分片和无存储版本的旧断点不能用于本版续算。预检分别报告 `read_driver` 和 `write_driver`。联合断点的标识见[多域发布](SurfaceSampling.md#核心独立多域步末发布)。平行板统计工具的独立 `Complete` 第三字段为 `mpio_v2`，日志记录 `driver=mpio`。

`LBM_HDF5` 记录每层最大本地块数、字节数、批次大小及调用数。单批上限不代表进程总峰值。写入秒数见 `LBM_CHECKPOINT`，读取秒数见 `LBM_RESTART_LEVEL`，后者包含每层读回和解码，不含其后的 Halo 重建与边界回填。

所有秩先同步完成 HDF5 写入、刷新和关闭。单层普通求解在断点间隔大于一步、无探针且无断点扩展时，周期保存可由秩 0 在后台对已关闭的文件执行 `fsync`，后台任务不调用 MPI 或 HDF5。每个粗步结束时，若有待发布断点，各秩主线程通过一次 AMReX 最大值归约共同检查同步任务。只要有任务未完成，就保留各秩的本地结果并继续推进。下一次保存、推进结束或销毁前会等待任务结束。仅当全秩同步成功时才由 I/O 秩发布断点，随后通过 AMReX 归约确认发布结果。周期保存恰逢终步时也会等待后台任务完成，避免重复保存。非周期的终态补写及其余场景同步完成发布。恢复以 `Complete` 为准。普通和联合断点的 `Header` 与 `Complete` 必须是普通文件，文件大小加上末尾空字符须小于 `INT_MAX` 字节。

T75 用 `--section restart`、`--section integrity`、`--section model` 分别检查逐位恢复、完整性和模型身份。完整性检查包含拒绝退役驱动配置且不生成断点。T77 对照 MPIO 的逻辑块、峰值 RSS 和读写耗时。普通关闭耗时不能代表掉电持久化吞吐。

按[默认分区下的选测](../Tools/regression_selection.md#默认分区下的选测)运行 T75 和 T77。改变读写进程数时保留默认分区，不传入其他映射或权重。

```sh
python3 Tests/Core/T75_checkpoint.py "$writer" "$solver" --default-mapping-only
python3 Tests/Core/T77_checkpoint_io.py "$solver" "$package" "$out" \
  --nu 0.0048 --ranks 4 --read-ranks 2 --repeats 3 --default-mapping-only
```

### 普通 AA 的 AMReX 原生断点试用

在独立构建目录配置 `-DLBM_NATIVE_AA_CHECKPOINT=ON`，要求 FP32 分布函数。默认构建关闭此选项。只有普通断点省略 `io.hdf5_driver` 与 `checkpoint.hdf5_driver`、未启用探针且没有 `surface_sampling.output` 时，试用构建才写 `ifab`。显式 `auto` 或 `mpio`、带历史的采样、联合断点及平行板统计仍用 MPIO。该选项独立于案例包格式和科学场输出。

试用构建按头标识读取带 `storage=2` 的 HDF5 V3 或 `LBM3D_RESTART_IFAB_2`。默认构建只支持前者。保留原程序、案例包和最近一份可用 MPIO 断点。需要换回原格式时，用试用构建恢复普通断点，在新前缀下显式指定 `checkpoint.hdf5_driver = mpio`，核验新断点后再切换程序。不得通过修改标识换格式。

普通 AA 原生断点每个保存步生成一个多文件目录。目录根部包含 `Header` 和 `Complete`，每层 `AA_层号` 下有 `Manifest`、`Batch_批号_H` 和一个或多个 `Batch_批号_D_*` 数据文件。恢复时将 `restart.path` 指向整个步目录。原始四字节槽和奇步边界尾部放入锁页内存中的 `amrex::iMultiFab`，由 `amrex::Write/Read` 写读。计算分区和数据所有权始终取自求解器的 `DistributionMapping`。归档只选择遍历顺序，不转移块的所有权。

- 所有批次使用 `LBM3D_IFAB_INDEX_4`。首行依次记录标识、层步号、块数、窗口字节数和段数。连续顺序为 1 段，交错为 4 或 8 段。前三版清单不再读取。
- 多进程扩批时，I/O 秩按实际块大小与归属比较连续顺序和 4 段、8 段交错顺序。把全局块号均匀分成若干连续段，余数分给最前面的段，按各段第一个块、各段第二个块依次取出。仅当批次严格减少、预计头文件与数据文件总数不增时才交错。若有多种可选顺序，优先批次少、预计文件少、段数小的顺序。实际数据文件数还取决于 AMReX 调度。
- 每批起止位置按物理序号记录，左闭右开。读端由窗口和段数重建排列，校验全局块号和摘要后按当前归属恢复。

每批至多 1024 块。第二、三版清单允许全局合计 128 MiB，普通块在每秩每批仍限 32 MiB。超过 32 MiB 的单块必须独立成批，上限 256 MiB。改变分区后，如果任一秩分到的普通块总量超过预算，所有秩均按该批文件偏移用 `amrex::IArrayBox::readFrom` 逐块校验和恢复，每秩同时只暂存一个块。每层每秩待回填边界及其索引另限 256 MiB。GPU 编解码缓冲按本地最大块规划。以上限额只约束对应载荷，AMReX 内存池保留量、网格、文件缓冲与求解场需要另计。

每层目录包含 `Manifest`、每批的 `Batch_<编号>_H` 和 `Batch_<编号>_D_*`。同步写入期间将 AMReX 输出文件数限制为原配置与 2 的较小值，完成即恢复原配置。该设置在进程内共享，不能与其他 VisMF 写入并发使用。单进程和多进程都对每两批写出安排一次持久化检查，末尾单批照常核验。读取时仍按单批执行。每批传输后先释放锁页载荷，仅暂存至多两批的形状、摘要、文件头和偏移。至多四个秩按数据文件载荷分担同步与完整回读，批头同步分给预计剩余负载最轻的秩。各秩先处理所分配的数据文件，再处理批头，统一确认成功后按原顺序登记清单。某批文件损坏可能在下一批写完后才发现。所有层通过后才准备 `Header.tmp` 与 `Complete.tmp`。每个文件分别同步、关闭、核对身份并排他链接。先发布 `Header`，同步断点目录及父目录，再发布 `Complete` 并同步断点目录。临时文件不能用于恢复。只从写入程序已确认成功且标记和数据均通过校验的目录恢复。若恢复失败，放弃当次初始化。共享文件系统需支持同目录硬链接、文件与目录同步。若写入进程仍活动，应等待发布结束。无效目录保留供诊断，重试应换新前缀。文件总数还取决于块分布，生产定容前需在目标文件系统实测。

`LBM_NATIVE_PLAN` 记录各层连续顺序与所选顺序的批次数、活跃秩、容量截断原因及文件分布。活跃秩指批内有载荷的秩，实际并发写入受文件调度限制。`LBM_NATIVE_AA` 分秩、分层记录批次数、持久化检查组数、逐块恢复批数、最大暂存载荷、传输、文件同步、回读及等待时间。传输包含屏障，文件检查包含同步、回读和协调。批头同步 `batch_header_sync_s` 包括打开与关闭，数据文件的 `data_sync_s` 仅计 fsync，`data_max_s` 记录其中最慢的一次。`payload_read_s` 包含在完整回读与摘要计时 `reread_s` 中。`index_*` 细分清单关闭发布、文件同步、回读和目录同步。分项不可重复相加。

`LBM_NATIVE_PREFLIGHT` 记录各层原生归档预检。开启资源报告后，`LBM_NATIVE_TAIL` 记录恢复时各层各秩延后回填的耗时。`LBM_NATIVE_PUBLISH` 按文件归属记录两份顶层文件的准备、同步、关闭和链接、目录同步时间。`complete_s` 包含提前准备临时标记的时间，`header_s` 已扣除该时间。总写入时间看 `LBM_CHECKPOINT`，读取与还原时间看 `LBM_RESTART_LEVEL`。用 `python3 Tests/Core/T75_checkpoint.py "$writer" "$solver" --native-aa --two-gpu` 检验第四版小窗口、扩批、交错、跨分区续算、MPIO 回读及损坏拒绝。T77 继续单独核验显式 MPIO。

## 原生网格截面与性能剖析

### 多节点验收准备

[T74](../Tests/Core/T74_mpi_profile.py) 的 `--min-nodes` 检查 MPI 主机名和每个 rank 的显式 GPU 绑定，按节点汇总每层的块数、格点更新数和最长 rank 层耗时。省略时保留原有逐层输出。允许不同节点复用本地 GPU 编号，同一主机内每个可见设备标识只能出现一次。GPU 标识取自 `CUDA_VISIBLE_DEVICES`，需要各 rank 使用同一套节点内编号或唯一 GPU UUID。统计依赖 MPI 主机名能区分物理节点，不能验证实际硬件隔离。下例要求至少两个节点，每节点两个 MPI 进程，沿用全局按 rank 分区。为观察非连续编号，可将 Open MPI 的 `--rank-by node` 与 `--rank-by slot` 分别运行一次。

```sh
export LBM_GPU_MAP=0,1
mpirun --map-by ppr:2:node --rank-by node --bind-to none -np 4 \
  python3 Benchmarks/TGV3D/rank_gpu.py "$solver_hooks" package.path="$package" \
  physics.nu="$nu" amrex.the_arena_init_size=0 max_step=60 \
  lbm3d.timing=1 lbm3d.progress_interval=60 package.mapping_detail=1 \
  lbm3d.mpi_profile=1 > profile.log 2>&1
python3 Tests/Core/T74_mpi_profile.py profile.log --ranks 4 --levels 1 --min-nodes 2
```

在两个节点上使用 T77，按默认分区由四个进程写出、两个进程读回。

```sh
python3 Tests/Core/T77_checkpoint_io.py "$solver" "$package" "$out" \
  --nu "$nu" --ranks 4 --read-ranks 2 --min-nodes 2 --gpu-map 0,1 \
  --mpi-options="--map-by node --bind-to none" --repeats 3 --default-mapping-only
```

使用已分配的两个节点，先确认所有节点均可读程序、脚本和同一包。上例用单层全周期 TGV，`nu` 取该工况的无量纲黏度。T77 要求输出目录为共享文件系统上的新目录，允许加载测试用的 RSS 采集库。分别检查写入、回读的节点数量和 GPU 标识，任何阶段不满足条件均失败。记录驱动、文件系统类型、条带、缓存状态、文件数及各 rank 的 RSS。按脚本记录的字节数除以写入时间或对应层总读回时间，得到应用层有效速率。不同节点可能共享缓存。用 T75 另测损坏和缺片，按调度器允许的方式注入单 rank 失败，确认无挂起及错误发布。节点内与跨节点字节数仍需单独测量。

### 性能剖析

开发接口设置 `lbm3d.sample_plane_path=center_y lbm3d.sample_plane_axis=1 lbm3d.sample_plane_position=96`。第二截面使用 `sample_plane2_*`。输出仅含未被细层覆盖的单元，保留各层实际格宽，HDF5 数据与 XDMF 入口须一起移动。CPU 测试目标 `lbm3d_plane_reference` 用 MultiFabUtil 的切片和细层遮罩作独立计数。GPU 路径直接采样物理宏观量。

使用启用 TinyProfiler 的独立 AMReX 安装可查看 `LBM.*` 区间。测试构建的 `lbm3d.mpi_profile=1` 与 `lbm3d.timing=1` 配合，按层输出 10 步预热后 20 步的逐 rank 统计。正式计时关闭剖析。剖析与正式计时均使用[默认分区](../Docs/LBM-project-constraints.md#默认分区)。

[回归选测](../Tools/regression_selection.md)中球体上限为 D96。五层六面缓冲案例启动前核对案例包。可复用同一候选 [T72](../Tests/Preprocess/T72_eb_scale.py) 的 `np4/package`。复用静态数据时仍分别取证前处理、跨分区读取与推进计时。

### 自选分层案例的通信诊断

使用验证构建和现有案例包，按[多节点验收准备](#多节点验收准备)中的方式启动求解器并绑定 GPU。保留默认分区，开启 `package.mapping_detail=1`、`lbm3d.timing=1` 和 `lbm3d.mpi_profile=1`。按实际进程数和层数检查日志，例如四进程五层案例使用以下命令。

```sh
python3 -B Tests/Core/T74_mpi_profile.py profile.log --ranks 4 --levels 5
```

该命令核对通信和逐秩负载，只用于诊断，不代替 T76 的完整检查或正式计时。`sample_send_peers` 和 `route_send_peers` 表示向多少其他进程发送 IBM 数据，调用次数另计。`odd_link_bytes` 是本地奇数步边界链接存储，`odd_link_updates` 是窗口内累计更新次数。保存、恢复和等待耗时分别记录，不计为 MPI 传输量。生产配置的资源日志见[用户手册](../Examples/InputNames.md#资源统计前处理和求解均可选)。

### 终态 Parallel HDF5 与 XDMF 3.0

使用带并行 HDF5 的 AMReX 求解器。开发输入为 `lbm3d.sample_plane_path`、`lbm3d.sample_plane2_path`、`lbm3d.surfel_density_path`、`lbm3d.volume_path`，均独立可选。指定无扩展名的前缀，程序在同目录生成同名 `.xdmf` 和 `.h5` 文件，见[普通输入示例](../Examples/InputNames.md)。终态文件根属性为 `layout_version=4`、`coarse_step`、`time`，与探针 CSV 和 AA 断点分开。写出遵循[统一驱动设置](#并行-hdf5-归档)，根进程在全体关闭 HDF5 成功后发布 XDMF。中断时可能留下未发布的数据及临时文件，重跑请选择新名称。

- 截面沿用包含请求位置的最细格心平面。只输出未覆盖的流体格和切格。相邻单元共享几何点，2:1 接边在粗格边上加入细格端点，Mixed 多边形保留粗格宏观量。单元值从物理方向按需读取。
- 表面保留 EB2 多边形绕序，完全相同的有限坐标共享一个点，使用流体侧面元质心重构的 Cell Data `rho`。不同 rank 的点编号可变，相同面元的几何和质心密度必须一致。
- 三维体场按层合并相邻矩形块，以隐式规则网格构成空间集合。单时刻外层集合使 ParaView 能识别时间。每区域独立存储 `[k,j,i]` 数据集，速度追加分量轴。块间按物理位置对齐，粗细接面为非共形。每 rank 每批最多 262144 格、128 个块片，按本地所有权采样。跨进程合并文件行时，选定的进程写入该窗口的密度和速度。各进程按相同顺序调用 HDF5，载荷采用独立 MPIO 传输。截面密度和速度按每批最多 65536 行一起编码，截面静态数组和表面字段每批最多 131072 行。
- 截面及体场的 Cell Data 包括 FP64 `rho`、`velocity`、`cell_width`、`fluid_fraction`，Int32 `refinement_level` 和 UInt8 `cell_kind`、`fluid_valid`。类别依次为 0 覆盖、1 全固体、2 切格、3 完整流体。只有 2、3 有效。体场先按 `fluid_valid = 1` 过滤。切格保留完整几何格，积分使用实际流体体积。覆盖格体积分数为 NaN。

参见[设计与实际布局](ScientificOutputDesign.md)及[验收记录](../Tests/Reviews/hf12_20261213.md)。

固定网格的输出计划跟随当前运行的实际块归属。启动时复用按层分布式读取的 EB2 记录，对请求的诊断只保存本地非规则格在块内的偏移和流体体积分数。体场首次输出时生成区域、批次及各进程一致的写入轮数，后续帧复用。请求曲面输出时首次读取本地面片并建立密度重构所需的块列表，各帧重新采样流体状态。重新分区续算时重建这些计划。

### HF14 科学场时间序列

在终态文件名之外设置 `lbm3d.series_interval_steps=N`，或在普通输入中写 `series.interval_steps = N`。N 为正整数。单层按完整步，多层在各层同步后按绝对粗步取样，包含起始状态、每个 N 的倍数和实际终态。恢复时保持物理时钟，为新段选择新文件名。该选项与纯推进计时互斥。

默认 XDMF 格式的每项输出使用一对文件。HDF5 根属性 `layout_version=5`，每帧分组 `/Step_<绝对粗步>` 保存 `coarse_step`、`time`，体场再分区域。首帧保存几何、连通表、层级、格宽及遮罩，后续 XDMF 直接引用首帧静态数据。每帧按当前物理方向重新采样 `rho`、`velocity`，表面只重构面元质心密度。同一段使用固定网格和分区。I/O 进程在帧内写入临时 XML。各进程关闭本帧的 HDF5 子对象，再共同关闭文件并确认成功，随后 I/O 进程补齐帧尾并关闭临时 XML。运行结束后发布 Temporal 集合。文件数量不随帧数或 rank 数增长，元数据与帧数和每帧区域数成正比。同一段内复用首帧建立的采样计划和网格归属，恢复到新段时重新建表。

[输入示例](../Examples/InputNames.md)与[单机验收记录](../Tests/Reviews/hf14_20261213.md)。

## FW-H 采样通信

实体面、穿透面与 IBM 反射交换共用 [PeerExchange](Case/PeerExchange.H)，在 AMReX 全局通信域按对端区间收发双精度主机数据。各模块分别管理缓冲区、投递时机和等待位置。建表时按当前分区确定非空对端与连续区间，换分区恢复时重建。实体面按几何所有权重构，再按全局归档行重排。仅远端行通过 MPI 传递四个 double，本地行在收发期间直接落入最终位置。静态几何和面元编号仍使用一次性集合通信。

每个计划同一时刻只处理一帧。多秩时所有秩以相同顺序取得 AMReX 消息标签，包括没有远端行的秩。接收完成前禁止读远端行，发送完成前禁止复用共享暂存区。实体面 `FWH_COST` 的 `exchange` 累计投递与显式等待的本地耗时，`pack` 包含本地落位与远端重排。各项最大值可能来自不同秩。

## 并行 HDF5 归档

[项目存储原则](../Docs/LBM-project-constraints.md#统一存储路线)适用于案例包、AA 断点、科学场和 FW-H。前处理与求解分别读取 `io.hdf5_driver`，断点写出可[单独指定](#并行-hdf5-断点)。省略或填写 `auto`、`mpio` 都使用同步 MPIO。其他配置值在启动时拒绝。各秩主线程串行调用 HDF5，按所有权独立传输数据，空秩仍参加必要的集体操作。

[块归档](CaseIO/BlockArchive.H)与[场及时序归档](CaseIO/ParallelSeries.H)共用 CaseIO 的文件标记、数据集校验和选区传输。科学场和 FW-H 负责字段、时间轴与发布顺序。AMReX 管理进程协调和空间范围，CaseIO 处理本地空选区、同步传输和关闭状态。并行文件和数据集在约定位置显式关闭，局部异常不能触发集体关闭。独立修复工具通过 [CaseIO 复制接口](CaseIO/RepairImage.H) 保留共享对象。内部归档接口不随 SDK 安装。

MPIO 每个逻辑归档写一个 HDF5 文件。文件保留 512 字节用户块，HDF5 签名位于偏移 512，根属性 `exaflow_mpio` 为值 2 的 `uint8` 标量。读端先识别文件布局，打开后核对属性与业务协议。历史分片不再支持。此标记不恢复已退役的独立 MPI-IO 断点或历史单文件布局。科学场和 FW-H 另有同名 XDMF 入口，写出结束后可直接打开。

FW-H 逐批先刷新数据再刷新提交计数。断点授权前关闭对应归档，等待相关文件同步成功。该顺序不提供跨文件掉电原子性。保留完整案例包与断点目录，断点引用的 FW-H 父档须保持原绝对路径。

### 归档迁移与存储限制

所有秩须能访问同一目录。FW-H 回放与修复使用 [mpio.py](../Postprocess/FWH/mpio.py) 核验生产归档。保留配套的 XDMF 和 HDF5 文件即可使用通用阅读器查看。

案例包和 AA 归档写入前按进程的单文件大小上限检查已知载荷。还需为索引和元数据预留空间。这个检查无法预测磁盘耗尽、配额变化或设备故障。

回退时先停止新作业，保留原始归档目录。在独立前缀安装旧程序，使用该版本生成的案例包、断点和对应采样历史，另选空目录写出。两个版本之间不共用续算输入。只有新格式断点时，旧程序须从原始输入重新前处理并重算。
