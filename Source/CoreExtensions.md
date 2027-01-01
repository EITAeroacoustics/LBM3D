# 核心接口与步末观察

本文梳理自 `015cd60` 开始的核心架构演进。下文以步末速度采样为例说明扩展边界，沿用配置文件、V25 案例包、断点标识和生产探针格式。

## 架构职责与命名

开发从 [冻结基线 `exaflow-core-baseline-20261215`](../BASELINE.md)开始。以下六类职责用于决定代码放在哪里。实际编译和链接边界见[求解器说明](README.md)，同一类职责可以由多个目录协作完成。

| 逻辑职责 | 实现位置 | 开发时关注的问题 |
|---|---|---|
| 应用与运行管理 | `Application` | 读取运行配置，形成计划，装配求解驱动、断点、诊断及物理模块适配器 |
| 前处理 | `Preprocess` 和各案例的初态实现 | 定义物理区域与加密策略，调用 AMReX 和 EB2，生成 V25 案例包 |
| 求解调度 | `Solver` | 管理初始化、层级步进、停止条件及进度，独立于具体案例 |
| LBM 数值核心 | `LBM3D`、`Refinement` | 每层维护 AA 状态，执行碰撞、流移、边界及同层和层间输运 |
| 物理模型 | `IBM`、`LBM3D` 中的模型实现及应用适配器 | 区分已独立的浸入边界模块与仍在内核中编译的湍流和壁面模型 |
| 公共基础设施 | `Input`、`Case`、`CaseIO`、`Model` 和外部库 | 提供输入、共享类型及存储。AMReX 管理网格和分区，MPI、CUDA、Parallel HDF5 支撑并行执行 |

### 应用内部的编译边界

在同一个 CUDA 构建目录内，生产程序、原生参数契约程序和 T17 复用内部对象。以下目标不安装为 SDK 库。链接关系以 [CMakeLists.txt](../CMakeLists.txt) 为准。

- `exaflow_diagnostics` 包含与测试钩子无关的诊断、点采样和科学输出。三个随钩子变化的实现归入 `exaflow_observers`。生产关闭钩子时，T17 直接复用这两个对象库。开启钩子时，仅这三个文件另编 T17 的无钩子版本。修改宏依赖时需复核这种分组。
- `exaflow_main` 提供求解程序入口，`exaflow_config_entry` 提供用户配置入口。原生参数契约程序仍使用自己的 ContractInput，区域夹具使用自己的 main。`exaflow_parameters` 在应用、生命周期和壁面契约间复用参数解析。显式保留断言的专项仍单独编译相应实现。
- 内部静态库 `exaflow_runtime` 汇集应用对象，以 AMReX 的设备架构与可重定位代码设置完成设备链接。生产程序、契约入口和场输出跟踪入口共享同一构建目录的结果，测试入口与跟踪包装器留在各自的可执行文件中。ConfigEntry 与跟踪包装器只编译主机代码，ContractInput 因包含 AMReX.H 使用 CUDA 前端，不提供跨单元设备符号。新增设备代码进入对应的应用对象库。T17 和自带 main 的 FW-H 区域夹具各自完成设备链接。
- 在启用设备分离编译时，CMake 对静态库的设备链接可能只建立顺序依赖。用显式依赖的入口对象副本把上游静态库变化传递给设备链接。改变链接边界时同步核对 `main_object` 的文件依赖，保持 `exaflow_main` 只有一个入口对象。GNU ar 的薄归档引用本构建树对象，仅用于内部链接。安装和 SDK 导出不包含该归档。
- [PointLayout.H](Sampling/PointLayout.H) 只提供点位和归属数据约定。[SamplePointPlan.H](Sampling/SamplePointPlan.H) 提供点定位和分块执行接口。需要将结果按 CSV 顺序收集的实现再包含 [PointGather.H](Sampling/PointGather.H)。应用配置声明不依赖收集缓冲或文件读取器。

### 后续扩展的先后关系

按 `3fe8a76` 复审。保留现有单层与分层驱动、每层数值状态和 AMReX 分工。将新增接口限制在每项功能的实际调用处。以下为实施计划，并非已交付功能。

| 开发线 | 先完成 | 何时组合 |
|---|---|---|
| [LES 与壁面律](PhysicsModelInterfaces.md) | 应用层核对配置，AA 与 IBM 共用松弛分派。平壁与曲壁各自管理取样和施加方式 | 固定 STL 默认普通反射。启用曲壁 WMLES 时核对几何、壁面律、取样高度与断点身份 |
| [区域与固体](RegionAssembly.md) | 固定域中双 STL 独立归属与逐体统计，另用无桨双域验证同步和独立运动 | 固体归属和区域运动均通过后接带桨算例。滑移交换、固体反射及壁面反馈分别验收 |
| [采样与离线积分](SurfaceSampling.md) | 人工双桨回放、固定盒、单体 Surfel 面元质心、双球、多转子依次接入。时序读写与离线积分可用人工数据并行开发 | 双球依赖具名固体，旋转固壁依赖全域时钟与姿态。积分不依赖动量交换载荷或 LES |
| 产品命名 | 产品使用 `exaflow`，方法与数值核心保留 `LBM3D` | 不与数值、文件格式或模型接口迁移放在同一提交 |

共用信息只保留一个来源。案例包提供静态几何和归属，区域运动参数提供姿态，驱动提供时刻，观察者只消费只读视图。不同用途的采样保持各自时序，壁面律采样可以影响本步输运，积分面采样只读同步后的状态。

### 从配置到求解

1. `InputSession` 处理输入和生效记录。`ReadRunConfig` 汇总本次执行的 `RunConfig`。`SolverInput` 适配求解参数和模型设置，`SolverParameters` 只携带数值推进和运行控制所需的参数。
2. `RunPlan` 供预检和正式求解共用。`GridMappingPlan` 根据 `PartitionOptions` 调用 AMReX 逐层分区，汇总资源估算。`CheckpointPlan` 确定断点读写计划。
3. `DiagnosticsConfig` 表达输出请求。`PreparedDiagnostics` 保存掩码、探针计划和观察者。掩码由使用方借用，准备完成后须保持其地址和生命周期。
4. `RunSession` 持有本次执行所需的驱动及运行资源。`SingleLevelDriver` 调度一个完整计算域，`FixedHierarchyDriver` 调度固定层级及子步。两者共用 `RunControl`，每层数值状态由 `lbm3d::LBM3D` 持有。

### 启动和输出容量

- [GridMappingPlan](Application/GridMappingPlan.cpp) 统一计算每盒含 ghost 的 AA 字节与有效格初态字节。根秩按实际归属核对 AA 限额。[RunPlan](Application/RunPlan.cpp) 按本秩同时存活的数组核对物理上限。初态主机暂存按层取峰值，设备暂存按单盒计。恢复跳过初态宏量，断点读写另计。实际分配量仍从 FAB 读取。
- [ArrayCapacity](LBM3D/ArrayCapacity.H) 负责本地字节计算与上限判断。[ArrayBudget](Sampling/ArrayBudget.H) 在已有集合点协调首错，按需报告峰值与全作业总量。空秩也须参与。仅采样器检查首次分配时可用的设备空间。
- [VolumeTiles](Output/VolumeTiles.H) 按格式累积每秩的主机展开量。Plotfile 合计各层本地盒，CGNS 取最大单盒，XDMF 无整盒展开。预检使用本次分区，写出时另验实际局部编号、层时钟和打包顺序。

### 选择名称

| 后缀 | 职责 | 示例 |
|---|---|---|
| `Solver`、`Driver`、`Control` | 分别表示求解状态与算法、求解生命周期调度、运行控制 | `SingleLevelDriver`、`RunControl` |
| `Config`、`Options`、`Parameters` | 完整配置、某项功能的选项、供算法或驱动使用的参数 | `RunConfig`、`PartitionOptions`、`SolverParameters` |
| `Plan`、`Session` | 执行前形成的计划、一次运行持有的状态和资源 | `RunPlan`、`RunSession` |
| `Boundary`、`Interface` | 物理边界、层级或区域之间的连接 | `OpenBoundary`、`CoarseFineInterface` |
| `Exchange`、`Transfer` | 数据路由与交换、数值传递算法 | `HaloExchange`、`CoarseFineExchange`、`VolumetricTransfer` |
| `Observer`、`Correction` | 只读采样、按明确时序修正状态 | `StepObserver`、`PopulationStepCorrection` |
| `Adapter`、`Reader`、`Writer` | 模块适配、读取、写入 | `SurfelRunAdapter`、`PhysicalPopulationReader`、`CheckpointWriter` |

名称优先说明对象和动作，避免仅用 `Manager`、`Handler`、`Helper` 或 `Utils` 概括不同职责。断点文件中的 `driver` 指 HDF5 存储驱动，解析函数为 `ParseCheckpointDriver`。用户配置键和存储标识保持原义。

### 单层推进接口

需要自己控制时间循环时，链接 `LBM3D::kernel`，按[独立内核示例](../Tests/PackageConsumer/kernel.cpp)构造一层，集体调用一次 `InitData()`，每步集体调用 `AdvanceOneStep()`。调用方负责停止条件及同步后输出。需要内置运行控制时，使用 `#include <SingleLevelDriver.H>` 和 `lbm3d::SingleLevelDriver`，继续链接 `LBM3D::solver`。将 SDK 安装到新目录并重新构建调用方。运行配置见[用户手册](../Examples/README.md#六面边界和分组探针)。

### 求解器接口迁移

从 `main@b5bc54dd` 升级时，`JointSurfacePlan` 增加了持久传输缓冲和行视图，私有布局已变化。请将 SDK 安装到空目录，并用同一套头文件与库重新编译、链接外部调用方。回退也要成套切换。`StorageBytes()` 和 `InterfaceBytes(parent)` 保留原收发容量之和。查询实际设备暂存容量请使用 `HaloDeviceBytes()` 和 `InterfaceDeviceBytes(parent)`。用户配置和断点格式无需转换。

从 `main@80a1fa04` 升级时，请将 SDK 安装到空目录，重新配置并编译所有 C++ 和 CUDA 调用方。包版本号本身无法保证二进制兼容。以下入口均使用 [PhysicsParameters.H](LBM3D/PhysicsParameters.H)。

| 入口 | 新增参数位置 | 可编译示例 |
|---|---|---|
| `LBM3D` | `nu` 后，移除末尾系数和层号 | [单层内核](../Tests/PackageConsumer/kernel.cpp) |
| `SingleLevelDriver` | `SolverParameters` 后、案例定义前 | [单层驱动](../Tests/PackageConsumer/main.cpp) |
| `FixedHierarchyDriver` | `SolverParameters` 后、各层定义前 | [分层驱动](../Tests/PackageConsumer/hierarchy.cpp) |

默认分子路径传入 `lbm3d::PhysicsParameters{}`。原 `SolverParameters::smagorinsky_cs` 改填 `physics.relaxation.cs`，默认滤宽比为 1。原 `spalding_layer` 为零时保持 `physics.planar_wall` 为空。正层号仅用于满足通道约束且 Cs 为正的单层平壁。以下示例沿用原同格反射。

```cpp
lbm3d::PhysicsParameters physics{};
physics.relaxation.cs = 0.10;
physics.planar_wall = lbm3d::PlanarWallParameters{4};
```

格面插值需显式指定 `physics.planar_wall->reflection = lbm3d::WallReflection::ShiftedCentered`。切换反射方式请从案例包重新启动。松弛分派接收 `RelaxationParameters`，平壁律通过绑定参数的 `PlanarWallLaw` 实例调用。固定 EB2 曲壁从[应用层模型选项](Application/ModelOptions.H)进入独立的[反射修正器](IBM/ReflectedTransportCorrection.cpp)，不使用 `physics.planar_wall`。旧研究版的保护表已移除。普通反射调用见 [IBM 示例](../Tests/PackageConsumer/ibm.cpp)。旧研究包须用原几何和布局重新做普通前处理。

## 扩展前先确定改动边界

先查对应版本的验收记录，确定哪些功能已经通过、验收范围是什么。已验收模块默认沿用原实现。新功能的参数、状态、算法和测试由新模块负责，应用层只负责选择和连接所需模块。

| 需求 | 优先使用的接口 | 应保持稳定的部分 |
| --- | --- | --- |
| 增加初态或案例 | 前处理使用 `PreprocessCase` 和 `InitialMacroWriter`，独立求解案例使用 `CaseDefinition` 和 `InitialStateWriter` | AA 编码、初始化顺序和驱动 |
| 增加只读采样 | 实现 `StepObserver`，按需使用 `PhysicalPopulationReader` | 碰撞、Halo、层间同步和已有探针 |
| 增加模块专属配置 | 在应用层通过 `ReadOptions` 和 `OptionReader` 注册 | 通用解析、已有键的归属及默认值 |
| 增加运行期物理修正 | 参考 `SurfelRunAdapter` 封装模块生命周期，通过 `PopulationStepCorrection` 的 `Prepare` 和 `Apply` 接入 | 驱动器的步序、AA 写入归属及 Halo 完成时刻 |

### 添加前处理案例

以方管为例，开发者按下面的顺序接入一次，用户拿到程序后通过 `case.type` 选择。已有的初态、边界和分层规则可以表达工况时，直接提供新配置即可。

1. 在案例目录定义专用输入。参照 [SquareDuctInput.H](../Benchmarks/SquareDuct/SquareDuctInput.H) 读取体积力，声明允许的轴向边界，说明不支持加密的原因。专用键、默认值和内部参数映射只在这一处定义。
2. 实现返回 `PreprocessCase` 的工厂。参照[方管初态](../Benchmarks/SquareDuct/PreprocessCase.cpp)填充宏观量，声明边界和体积力。工厂声明与实现分开，确保输入解析可脱离 AMReX 测试。
3. 在[注册表](Preprocess/CaseRegistry.cpp)中将用户名称、工厂和参数读取函数配在同一项。需要固定表面的案例声明 `surface`。依赖可选案例库的头文件和注册项都放在 `LBM_HAS_BENCHMARK_CASES` 条件内。
4. 在 [CPU 构建清单](../cmake/PreprocessTargets.cmake)登记目标和安装模板，同步更新模块归属、[选测规则](../Tools/plan_regression.py)与[独立解析测试](../Tests/Reviews/test_user_input.py)。用安装后的程序核对预检、实际写包和求解。

共用的域、分块、逐面边界和加密由 [PreprocessInput.cpp](Preprocess/PreprocessInput.cpp) 处理。解析器在构造网格前运行。案例不能在此创建网格、读取分布函数或启动 MPI 通信。沿用现有选项的案例无需修改通用解析器、前处理主程序或求解驱动。

### 装配应用模块

以固定表面为例，[SurfelRunAdapter](Application/SurfelRunAdapter.cpp) 分两步准备资源。分区前，`ReadSurfaceOptions` 核对案例包、载荷、表面输出和计时约束。分区后，`PrepareSurface` 根据实际所有权读取数据，无表面时直接返回。预检和正式运行共用这两步。

[RunPlan](Application/RunPlan.cpp) 先创建 `PreparedDiagnostics`，再将掩码借给表面适配器，随后按掩码准备探针。掩码地址在运行期间保持稳定。适配器和观察者先于驱动销毁。测试专用观察者由[测试入口](../Tests/PackageConsumer/TestObservers.H)登记，生产构建不编入该入口。

新增模型涉及碰撞时，先检查 CUDA 内核的编译期选择、寄存器开销和关闭模型时的路径，再决定是否抽取共用接口。

例如新增步末速度采样，可参照[独立观察者](../Tests/PackageConsumer/VelocityObserver.cpp)及 [T84](../Tests/Core/T84_step_observer.py)。采样模块自己管理缓存与输出。关闭采样时，已有推进和续算路径保持原有行为。

确需修改已验收模块时，在改动说明中列明复现依据或具体接口缺口、最小改动位置和受影响的调用方。将基础改动与功能实现分开审查。用原有案例核对默认路径，再验证新增功能。若仅靠现有接口即可实现，保留原模块源码。

## P0 从安装包确定依赖

前处理、CUDA 求解和独立 CPU 求解的完整开发安装各用一个前缀。表中“求解”适用于两种求解后端。仅安装 `Runtime` 适用于运行算例。完整头文件清单由 [CMakeLists.txt](../CMakeLists.txt) 的 `lbm3d_caseio_headers` 及各后端 `install(FILES ...)` 维护。

| 安装后端和导出目标 | 关键公开头文件 | 直接依赖的项目库 |
| --- | --- | --- |
| 前处理及求解 `LBM3D::caseio` | `CasePackage.H`、`EbPackage.H`、`SpongePackage.H`、`SurfelPackage.H` 及对应模型和记录类型 | 无 |
| 前处理 `LBM3D::caseio_writer` | `PreprocessCase.H`、`InitialMacroWriter.H`、`CasePackageWriter.H` 等写入接口 | `caseio` |
| 求解 `LBM3D::kernel` | `CaseDefinition.H`、`LBM3D.H`、`GridLayout.H`、`PhysicalPopulations.H`、`RelaxationPolicy.H` | 无 |
| 求解 `LBM3D::solver` | `SingleLevelDriver.H`、`PhysicalStateDiagnostics.H` | `kernel` |
| 求解 `LBM3D::hierarchy` | `FixedHierarchyDriver.H`、`CompositeMetrics.H` | `solver` |
| 求解 `LBM3D::ibm` | `ReflectedTransportCorrection.H`、`CompositeFluidVolumeCorrection.H` | `kernel` |
| 求解 `LBM3D::fwh` | `JointSurfacePlan.H`、`SurfaceData.H` | `solver`、`caseio` |

`StepObserver.H` 是应用层的只读观察接口。应用程序装配输入、案例包和所需库。`RunPlan`、`RunDiagnostics`、`ProbeSeries`、`Checkpoint`、输入解析器和 Halo 实现属于内部细节。外部模块从安装前缀获取头文件，不添加源码目录。开发者编译扩展，用户通过配置启用随程序交付的功能。

[模块检查](../Tools/check_module_boundaries.py)按目录检查源码依赖，分别核对前处理与求解的安装头闭包，并检查根 CMake 文件和 `cmake/*.cmake` 中生产目标的直接链接。包括私有依赖、显式别名和生成器表达式内的字面目标名。变量拼接、函数动态生成的边需要复核展开结果。用[反向链接负例](../Tests/Reviews/test_module_boundaries.py)验证规则，用[独立消费者](../Tests/PackageConsumer/CMakeLists.txt)实际编译和链接对应前缀，并检查错配 AMReX 后端会被拒绝。

### 如何验证新接口

在受影响的安装前缀上分别构建 [PackageConsumer](../Tests/PackageConsumer/CMakeLists.txt)。默认构建从导出目标读取公开目录，每个头文件使用单独的编译单元。即使消费工程启用 Unity 构建，也不能借用前一个头的包含顺序。编译通过后仍须运行链接、初始化和异常分支测试。

### 自定义初始化与恢复

用户配置启动时，`InputSession` 在 I/O rank 上核对工作目录和已声明的输出。求解入口注入 `CheckpointPlan::CheckWorkingDirectory`，在记录生效配置前检查独立迁移的断点层。输入库无需识别层文件名。此时案例包尚未打开，按有符号步号的有效位数限定可能的层编号，只查询这些路径，不枚举根目录或 HDF5 分片。后续按实际层数核对诊断输出和新断点前缀。预检和执行共用这条路径。

自定义初始化回调在每个 rank 上都要执行，包括没有本地块的 rank。`FillFromMacroField` 要求四分量宏观场可由主机访问，布局与分布函数一致，三个方向的幽灵层宽度均为零。调用 `InitialStateWriter::RestoreRaw` 时，同一层的所有 rank 必须提交相同的非负绝对步号。核心在按奇偶相位分支前用一次归约同时核对步号和初始化回调结果。奇数步还需提供 Halo 完成后的边界恢复回调，所有 rank 确认回调成功后再检查初始场。

单层和固定层级驱动器的 `after_init`、`after_step` 各自在所有 rank 上同时启用或同时关闭。所有回调都须按相同顺序完成内部 MPI 通信，才能返回或抛出异常。单进程保留原异常，多进程在回调结束后统一报告失败阶段、步号和故障 rank。调用方注册的 `after_step` 在每个完整步执行并协调一次结果，遇到墙钟轮询时复用该次归约。未注册时不增加逐步归约。

应用内部按绝对粗步号分别判断周期统计和切面或体场序列是否到期。仅有这些步后任务时，回调在绝对粗步 1 和各启用周期的整数倍步执行，两项同时到期也只回调一次、协调一次结果。其余步跳过回调及其结果归约。固定 EB2 也遵循这一规则，载荷和壁面采样的逐步需求由 `SurfelRunAdapter::ObservesSteps` 判定。关闭周期统计后，序列回调不会开启统计。步 1 是否写帧仍取决于输出间隔和终态条件。

周期断点按绝对粗步号调度，续算时从恢复步之后查找首次到期步。在该步之前或整个运行窗口内没有周期断点到期时，回调只按其他任务的需求执行。从首次到期步起，所有 rank 每个粗步都执行回调，确保及时轮询异步发布进度。各 rank 的本地写入进度不参与调度决策。

续算仍按绝对粗步号写帧，初态或恢复态与实际终态单独处理，同一步只写一次。墙钟轮询独立于回调间隔，未采样步也能按时限停止。单层终态检查和分层终态综合指标保持不变。启用逐步观察、面采样或质量收支时保留原有调度。

直接调用 `AdvanceOneStep` 时，最后允许到达的步号为 `std::numeric_limits<int>::max()`。达到上限后仍可读状态，不能再次推进。固定分层的停止条件还须给细层子步留出余量。

## 状态在哪些时刻可读

| 阶段 | 唯一负责写入的一方 | 观察约束 |
| --- | --- | --- |
| 建网、分区、分配 | AMReX 管理层级、块集合、映射和场。LBM3D 提供区域、加密策略及代价 | 本次运行按实际分区确定所有者，重启重新定位 |
| 初始化或恢复 | 核心按初态编码 AA，续算路径恢复分布和步数 | 驱动初始化回调中调用一次 `Initialize`，允许零步。恢复从断点绝对步开始 |
| 单层推进 | AA 内核、Halo 及边界按所属方向写入，既有修正接口处理指定分量 | 观察者不参与碰撞、通信调度或修正。禁止在细层半步读取复合状态 |
| 固定层级同步 | `FixedHierarchyDriver` 调度每个父步的两个子步，层间由 Chen 2006 传递 | 完整粗步后调用一次 `AfterStep`。第 ℓ 层步号为粗步号乘以 2 的 ℓ 次方 |
| 采样与输出 | 每个观察者仅写自己的缓存或文件 | [应用顺序](Application/RunPlan.cpp)为步末计时、观察、按需指标、曲面诊断、到期帧、周期断点。初始探针不补写第 0 步 |
| 断点提交 | 观察者刷新自己的输出，[断点写入器](Application/Checkpoint.cpp)发布 AA、索引及完成标志 | 仅在实际写断点时调用 `BeforeCheckpoint`。错误须在各 rank 一致传播，失败不得发布 `Complete` |
| 正常结束 | 应用在末次断点与终态检查后调用 `Finish` | 驱动销毁前结束读取、刷新并释放资源。不得依赖异常退出时的收尾回调 |

## P1　添加一个只读诊断

1. 实现 [StepObserver](Sampling/StepObserver.H)。仅 `AfterStep` 必需。在启动时确认输入、层级、格点、文件冲突及可用组合。预检只校验，不能分配推进状态、执行采样或发布结果。
2. 从 `Levels` 取借用的只读层。每次回调重新调用 `MakePhysicalPopulationReader()`，由 `ReadMoments` 解释 AA 奇偶步及 FP32 偏差编码。`DistributionState()` 提供布局和存储访问。不要把存储分量当作物理方向。回调返回前完成设备读取，不跨步保存 reader 或设备指针。
3. 所有 rank 按相同顺序注册和调用，空 rank 也维护一致的通信标签顺序。[示例](../Tests/PackageConsumer/VelocityObserver.cpp)通过 AMReX 的有效块和 `DistributionMap` 定位一个点。所有者完成本地读取，若与输出 rank 不同，只发送三个 FP64 数值。多点诊断沿用分组批处理，避免逐点同步和聚集整场。
4. 在包外用现有驱动的初始化和步末回调连接观察者，参见[单层入口](../Tests/PackageConsumer/observer.cpp)。应用内部由 [RunDiagnostics](Application/RunDiagnostics.cpp) 拥有观察者，[RunPlan](Application/RunPlan.cpp) 按需装配。未开启观察且无其他步末任务时传空回调，不为观察者新增显存、MPI 消息或归约。
5. 生产迁移限于分组探针。一个 `ProbeObserver` 持有全部组，继续批量采集并刷新 `LBM3D_PROBES_V2` 索引。重启样本仅供验证，探针从下一到期步写出。其他诊断、通用配置注册、断点身份和写状态扩展另行演进。

[积分面采样](SurfaceSampling.md)沿用同步步末观察接口。脱体面在格心之间插值，固壁在 Surfel 面元质心重构宏观量。两者共用 V2 时序写入器。独立后处理程序只读取 XDMF 入口及配套自包含 HDF5，不链接求解器或 IBM。

### 源码树外构建与回归

先将 [Tests/PackageConsumer](../Tests/PackageConsumer) 复制到源码树外。以下变量分别指向该副本、工作目录、完整 CUDA 安装前缀和匹配的 AMReX 配置目录。CPU 端换独立目录、安装前缀及依赖，分别运行。

```sh
cmake -S "$consumer" -B "$work" -DLBM3D_DIR="$prefix/lib/cmake/LBM3D" \
  -DAMReX_DIR="$amrex_dir"
cmake --build "$work"
ctest --test-dir "$work" --output-on-failure
```

在仓库根目录检查选测范围。T84 使用启用 TGV 的 CPU 前处理、关闭测试钩子的生产求解器和开启钩子的验证求解器，结果目录需尚未创建。

```sh
python3 -B Tools/check_module_boundaries.py
python3 -B Tools/plan_regression.py --core-only --explain
python3 -B Tests/Core/T84_step_observer.py "$pre" "$prod" "$verification" "$results"
```

仅验证版允许在求解配置中指定 `test.observer_cell = 0 12 10 13`，依次为层号和该层从零开始的三个格点索引。示例限无 EB2、未开启纯推进计时的有效格点。生产程序拒绝此键。T84 自动生成单层和固定两层 TGV 输入，核对零步、1～10 步、1／2／4 rank 的速度、探针文件、断点刷新顺序、2 写 4 读续算和非法配置。样例不向普通用户增加输入要求。

若新功能需要写 AA、改变层间同步或重新分配网格，先明确每个分量的唯一写入者、时间语义、通信和内存开销，再单独评估核心接口变更。只读观察者没有这类权限。

## P2　声明配置和文件

求解程序在 [run.cpp](Application/run.cpp) 把 `ReadRunOptions` 传给 [InputSession](Input/InputSession.cpp)。该回调读取模型选项，普通求解还会调用 `ReadDiagnosticOptions`。前处理继续使用自己的入口。新诊断在[应用装配处](Application/DiagnosticOptions.cpp)注册一次，模块同时声明用户键、内部参数、合法值和读写文件。保持 `Input` 不依赖 `Application`、求解器或物理模块。

| 时刻 | 负责方 | 约束 |
| --- | --- | --- |
| 解析配置 | [OptionReader](Input/UserInput.H) 与模块读取函数 | 用 `Has` 判断是否启用，用 `Read` 消费键并检查值数、默认值与范围。需要单位或枚举转换时显式调用 `Set`。未消费的键最终拒绝。此阶段不查文件系统、不启动计算 |
| 声明文件 | [ReadProbes、DeclareProbe、DeclareField](Application/DiagnosticOptions.cpp) | 通过 `Files().Input` 和 `Files().Output` 登记真实文件名。每个派生文件保留用户来源键。多个读取者可以共享同一输入 |
| 启动与预检 | [FilePlan](Input/FilePlan.cpp) | 仅 I/O rank 检查实际父目录、案例包边界、已有文件、符号链接、输入输出重名和输出间别名。用户路径在创建有效配置记录前检查。内部 AMReX 入口复用相同规则，按前缀规划 HDF5、XDMF 和暂存入口 |
| 规划断点 | [Checkpoint](Application/Checkpoint.cpp) | 使用已解析的路径和来源键核对可能的保存步，包含初始步、续算、周期、终态与墙钟停止。按请求的输出数量检查，不遍历全部步号 |
| 实际写入 | 各文件写入器 | 预检不占用文件。创建、刷新和发布时仍需独占保护及跨 rank 错误传播。新增临时文件时在同一声明中登记，保持写入器与声明名称一致 |

分组探针在省略 `probe.groups` 时关闭。每组点表使用无量纲物理坐标，`fields` 按用户顺序转换到 `rho`、`ux`、`uy`、`uz`。启用后必须显式给出正整数粗步间隔。两组可共用点表，结果文件及其 `.partial` 分别按组登记。科学场同步登记 `.xdmf`、`.xdmf.tmp` 和 `.h5`。例如 `probe.slow.output_file` 与某次断点目录冲突，错误会包含该键、文件名和步号。

普通只读模块增加配置或输出时，修改模块实现、应用注册点和对应测试即可。通用解析器与断点写入器无需增加模块名称判断。需保存新状态、引入新时间语义或修改断点身份的功能要独立设计。使用[按需测试说明](../Tools/regression_selection.md)选测，尤其核对预检与正式运行的错误原因、失败后的文件状态和重启时使用的绝对步号。

## P3　保护输入和发布小型文本文件

- 在 I/O rank 上用 [ProtectedInputs](Input/FilePlan.H) 保护案例包和续算输入目录。普通用户配置在预检和运行时都检查生效配置的写入目录。新文件经 `FilePlan` 检查实际父目录与规范路径。按步生成的断点目录由 `CheckpointPlan` 检查规范父目录。预检时不要占用目的文件名。
- 内部 AMReX 参数入口也检查已声明的诊断输出。保留允许覆盖的格式时，已有目标必须是只有一个链接的普通文件，避免截断硬链接指向的输入。内部工具、纯计时作业不写生效配置，调用方仍须把工作目录放在输入目录外，给第三方日志和异常回溯留出独立位置。
- CPU 和 CUDA 应用共用 [StagedTextFile](Input/StagedTextFile.H)。前处理导出布局时，独占创建同目录下的 `.partial`，以流式方式写 AMReX 给出的盒顺序，关闭成功后通过硬链接无覆盖发布。文件系统必须支持同目录硬链接。任何一步失败都不能覆盖已有文件。中断可能留下暂存文件，程序不会自动删除其他作业的文件。
- 仅请求布局输出时，I/O rank 在发布后广播一个成功标志，各 rank 在写包前统一检查。布局发布与案例包提交各自独立。布局可用于重放，只有包内的 `Complete` 表示写包完成。大规模场继续由 Parallel HDF5 分布式读写。
- [布局回归](../Tests/Preprocess/refinement_regions.py)用两个作业争抢一个文件名并与获胜布局核对。[T82](../Tests/Core/T82_probe_checkpoint.py) 用 `--only restart` 覆盖多组续算、软链接和工作目录冲突。新增输出要同时检查正式名、所有派生名及拒绝后的目录内容。

## P4　把模型规则留在应用层

下文说明已实现的输入与续算接口。[物理模型独立化设计](PhysicsModelInterfaces.md)列出局部 LES 和标量壁面律的拟议接口及迁移范围。[螺旋桨滑移网格设计](LESAndSlidingInterface.md)单列参考系、跨域传递和区域调度。[区域与固体装配](RegionAssembly.md)描述每区独立的运动和区内多个具名固体的归属。模型参数不承载转速、几何清单或界面拓扑。

[模型选项](Application/ModelOptions.H)集中定义可接受的参数组合。模型与输入文件、案例包、续算标识的连接由[应用层](Application/ModelOptions.cpp)维护。通用输入模块提供键值、缺省值、原始位置和错误报告。

| 扩展点 | 职责 | 核查方式 |
| --- | --- | --- |
| `ReadRunOptions` 和 `ReadModelOptions` | 注册用户键，读取数值并把错误归到源文件、行号和字段。T16 也校验模型，保持固定计时条件 | 比较省略默认项和显式默认项，检查不适用的残留参数 |
| `ModelOptions::Parse` | 用户配置与内部 AMReX 参数共用不依赖网格的组合规则。缺省系数与显式零值必须区分 | 用 [T17 的主机侧检查](../Tests/Core/final_state_contract.cpp)固定组合规则和标识文本 |
| `ValidatePackage` | 在 `RunPlan` 构造前核对层数、几何、边界和海绵约束，预检与运行共用 | 选择目标案例包验证允许和拒绝路径，具体采样数据仍由对应模块验证 |
| `AppendIdentity` | 只追加影响续算的模型信息。保持字段顺序和调用方精度，层间算法与分布存储身份仍由断点模块管理 | 用既有断点验证跨分区续算，覆盖单层、分层和奇偶步 |

引入新参数时先判断它是否影响状态演化或新增可恢复的状态。仅改变配置解析和报错时，修改应用层和相关测试即可。若要修改碰撞、边界输运、通信或新增常驻场，须单独说明所有权、时间层、显存和断点需求。模型选项只参与启动与续算校验，不在格点循环解析字符串。

核心分支按 `--core-only` 选测，计算固定采用静态网格、`laminar` 和 `resolved`。其他模型在 T17 中仅核对参数和标识文本。启用模型的求解、壁面采样及专属续算由相应模块分支另测。

## P5　保证配置可重放

每个启用的用户键只调用一次 `Read`，每个内部参数只赋值一次。两个模块写入相同值也会报错，以免其中一个改动后被另一个静默覆盖。

- 用 `Has` 判断选项是否存在。多个步骤需要同一个值时，复用 `Read` 返回的只读 `Entry` 或传递已经解析的值。
- 原样映射用 `Read(key, target)`。需要转换时用 `Read(key)` 后调用 `Set(target, values)`，不要先写原值再覆盖。例如 `case.type = fixed_stl` 在生效配置中保留用户名称，内部仅写一次 `case.kind = uniform`。
- 缺省值按单词逐项传入。每个单词须非空，不能含空白、`#`、`=` 或 NUL。否则写出的生效配置可能无法按原意读回。
- 用户在文件中重复填写会收到 `duplicate key`。若出现 `module configuration conflict`，开发者应检查重复的 `Read` 或同名内部目标。保持注册顺序独立，不靠调整顺序解决冲突。

用 `python3 -B -m unittest Tests.Reviews.test_user_input` 在临时目录编译并运行[独立解析测试](../Tests/Reviews/test_user_input.py)。它只需 C++20 编译器，不依赖 AMReX、MPI 或 GPU。重放比较内部参数，注释中的默认值来源允许变化。

## P6　校验模块依赖和安装接口

[模块边界检查](../Tools/check_module_boundaries.py)按目录和实际库分两层检查。新增源码时先确定所有者，避免让基础库依赖上层实现。

- `Source/Solver` 默认归单层求解库。分层驱动、复合指标及其计划归 `lbm3d_hierarchy`。分层库可以使用基础库，反向包含头文件或直接编入源文件均会被拒绝。
- `Source/CaseIO` 默认归读取库。写入器归 CPU 端 `lbm3d_caseio_writer`。共享目录中的上层组件在 `SPLIT_COMPONENTS` 登记一次，私有头也遵守边界。
- 静态检查覆盖 `add_library`、`add_executable`、`target_sources`、`target_link_libraries` 中的项目字面路径、显式别名和对象库依赖。验证钩子的实现只允许登记在指定目标。变量拼接、动态生成路径、条件分支的实际启用状态仍需对照构建产物。
- 两个后端中任一安装清单包含的公开头发生变化时，[按需选测](../Tools/regression_selection.md)同时选择 `consumer`。新头文件还需要独立登记自身功能测试。私有实现变化继续按相关功能选择。
- [可选开发案例](README.md#原生开发案例与并行案例包)各自拥有 `PreprocessCase.cpp`。独立工具 `lbm3d_layout` 只依赖外部库。新增此类生产构建入口时，同步核对 `EXTERNAL_SOURCES` 与 `ALLOWED_LINKS`。
