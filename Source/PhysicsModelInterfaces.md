# P4 物理模型接口与迁移方案

> 本版本以[LES 冻结范围](../Release/LES/README.md)为准。仅接受 resolved 和平壁 spalding。下文涉及曲面壁面函数、采样和研究测试接口的内容属于历史设计。

**迁移进度（2026-12-15）**　P1 已拆分 [kernel 与 solver](CoreExtensions.md#单层推进接口)。P2 第一阶段将 AA 和 IBM 共用的主机松弛分派移至 [RelaxationPolicy.H](LBM3D/RelaxationPolicy.H)，碰撞公式仅依赖策略的 EffectiveTau。奇步拆分保留原分子松弛限制。平壁和曲面采样通过 [WallLaw.H](LBM3D/WallLaw.H) 分别绑定同一标量律，采样、单位转换和写回仍由调用方负责。自定义调用方直接使用 DispatchRelaxation 时须包含 RelaxationPolicy.H。只链接 ibm 的调用方若还使用单层驱动，需显式链接 solver。

**WMLES 支线进度**　应用层以 [SolverInput](Application/SolverInput.H) 保存完整选择，生成驱动用的 [PhysicsParameters](LBM3D/PhysicsParameters.H) 和独立曲面参数。两种采样器在内核启动前分别绑定四参数标量律。默认模型身份沿用旧文本，非默认值见[输入手册](../Examples/InputNames.md)。验证样例与生产构建分离，覆盖范围见[支线记录](../Benchmarks/ChannelWMLES/P4_RESULTS.md)。

**下文保留迁移设计。** 基线为 `codex/lbm3d-amrex-release` 的 `d4f53af`。本轮承接[已完成的应用层模型规则](../Tests/Reviews/core_p4_20261215.md)，进一步隔离内核选择和壁面律。下文新增的类型与函数均为拟议接口。模型的数值研究与物理验收仍按[湍流与壁面模型计划](TurbulencePlan.md)独立推进。

**当前范围。** 湍流闭合只考虑 LES，壁面函数独立选择。螺旋桨滑移网格的参考系、跨域输运和同步单独设计，见[两条开发线的接口与迁移方案](LESAndSlidingInterface.md)。[多域和多固体装配](RegionAssembly.md)持有区域、运动及固体归属。P4 不在驱动或松弛模型中预埋动网格开关。下文的零改动目标针对迁移后的同类模型扩展。

## 1. 怎样判断独立化完成

选取两个扩展任务作为验收样例。开发者在验证构建中分别增加一个只依赖本格信息的松弛策略、一个复用现有采样方式的标量壁面律。两次接入各自对照迁移后的基线，驱动、碰撞公式、采样链和通信调度应保持零改动。用户仍通过配置选择随程序安装的模型。

| 要增加的能力 | 开发者需要提供 | 复用的实现 | 需要另行设计的情形 |
|---|---|---|---|
| 局部有效松弛时间 | 参数、适用条件、断点标识、`EffectiveTau` 和注册项 | AA 与 IBM 的碰撞、Guo 力项、平衡态和存储 | 需要邻格梯度、第二个场、时间历史或改变碰撞算子 |
| 同类平壁或 EB2 壁面律 | 参数、适用几何、标识、`Solve` 和注册项 | 采样位置、分区交换、切向投影、离散写回和载荷 | 改变采样位置、壁面运动、矢量响应或新增状态 |
| 已有物理量的只读诊断 | `StepObserver` 及输出声明 | 步末观察和探针时钟 | 需要在子步中写数值状态 |
| 独立的分布函数修正 | 明确读写相位、方向归属和必要通信，评审后接入 `PopulationStepCorrection` | 已有单步修正时序 | 与现有修正争写同一槽、改变粗细同步或需要新的通信阶段 |

每类实现只获得所需数据。局部公式不能自行分块、读取 AA 原始槽、改变 ghost 宽度或插入全局同步。涉及新增自由度、额外输运方程、非均匀体积源或动态重网格时，先独立评审存储、调度和续算需求。旋转参考系对非均匀惯性冲量的需求在独立研究目标中验证，不改变固定域体积力契约。

## 2. 基线中的实际耦合

| 位置 | 现有行为 | 迁移目标 |
|---|---|---|
| [ModelOptions](Application/ModelOptions.H)、[SolverInput](Application/SolverInput.H) | 配置与原生输入共用组合校验，结果拆成 Cs、采样层和壁面枚举，再由 `SolverInput::Model()` 重建 | 应用层保留规范化选择，统一生成执行参数和续算标识 |
| [SolverParameters](Solver/SolverParameters.H)、[单层驱动](Solver/SingleLevelDriver.cpp)、[分层驱动](Solver/FixedHierarchyDriver.cpp) | 驱动直接读取具体模型字段，分层驱动识别平壁采样层 | 只传求解所需的强类型参数，共用几何约束检查 |
| [Collision](LBM3D/Collision.H)、[AdvanceAA](LBM3D/AdvanceAA.cpp) | 已经按模板调用 `EffectiveTau`，但派发以 Cs 是否为零识别模型 | 保留碰撞数学与调用次序，只替换主机选择入口 |
| [物理读取器](LBM3D/PhysicalPopulations.H)、[IBM 采样](IBM/PostCollisionCellSampler.cpp) | 读取器也保存 Cs，IBM 据此在旧态上重算碰撞后分布 | AA 与重算使用同一层的执行参数和同一个派发函数 |
| [平壁采样](LBM3D/ChannelWall.cpp)、[曲面采样](IBM/CurvedWallSampler.cpp) | 两处均直接调用 `SpaldingLaw::Solve`，距离单位、采样、投影及回写不同 | 共用壁面律计算接口，分别保留两条采样和写回路径 |
| [表面适配器](Application/SurfelRunAdapter.cpp)、[断点](Application/Checkpoint.cpp) | 前者识别 `EbSpalding`，后者按模型选择写标识 | 前者接收 EB2 反馈要求，后者继续委托模型写标识 |

## 3. 从配置到每层执行

### 3.1 应用层保留模型选择

保留 `ReadModelOptions`、`ModelOptions::Parse`、`ValidatePackage`、`AppendIdentity` 四个现有入口。先将一次运行的规范化选择保存在 `SolverInput` 中，后续派发、打印和断点均从该选择生成。配置文件与原生 AMReX 参数共用组合规则。直接调用 C++ 库仍须检查数值参数和实际几何，不能依赖应用程序已经预检。

拟议的应用层 `PhysicsPlan` 在预检和求解共用的启动路径中生成。它只持有按值传递的执行设置。每次运行从同一份 `ModelOptions` 构造一次，构造后只读。

```cpp
// Solver
struct PhysicsParameters {
  RelaxationParameters relaxation;
  std::optional<PlanarWallParameters> planar_wall;
};

// Application
struct PhysicsPlan {
  PhysicsParameters solver;
  std::optional<EbWallParameters> eb_wall;
};

PhysicsPlan MakePhysicsPlan(ModelOptions const& selected);
```

[输入适配](Application/SolverInput.cpp)完成组合检查后生成计划。`MakePhysicsPlan` 只转换已选模型，不读取文件或分配场。[RunPlan](Application/RunPlan.cpp) 仍用原选择校验案例包，再将 `solver` 交给驱动，将 `eb_wall` 交给表面适配器。计划只在装配期间存在，避免同一份参数在启动后有两个可写来源。应用和内部测试共用 `ReadSolverInput()`，从返回对象读取推进参数和模型选择。需要曲面反馈时，调用方必须显式装配 IBM。

| 数据 | 负责模块 | 生命周期和内容 |
|---|---|---|
| `ModelOptions` | Application | 一次运行。保留用户实际选择、缺省规则、显式零值及影响演化的参数 |
| `PhysicsParameters` | solver | 驱动与各层共用的参数值。包含 `RelaxationParameters` 和可选的 `PlanarWallParameters`，不含包路径、IBM 对象或 AMReX 参数表 |
| `EbWallParameters` | Application 组装，IBM 消费 | 仅在请求曲面反馈时存在。传递壁面律参数和所需采样条件。固定 STL 的普通反射仍独立启用 |
| 层内松弛策略 | solver | 从当前层分子 τ 和 `RelaxationParameters` 生成的设备值对象。每次受影响的内核启动前选择类型 |
| 采样、交换和回写资源 | `ChannelWall` 或 IBM | 按实际层、AMReX 块与本次所有权创建，随运行释放。每个 rank 仅保存本地数据和必要通信缓冲 |

建议的依赖方向为应用程序同时依赖 solver、hierarchy、IBM 和 CaseIO。hierarchy 与 IBM 各自依赖 solver。模型公式及设备参数随已有 solver 目标编译，solver 不反向包含 Application、CaseIO 或 IBM。CPU 前处理不引入 CUDA 模型实现。已有 `Source/Model` 继续保存共享的网格和数值约定。

### 3.2 公开构造入口的迁移

当前实现使用 `SolverParameters` 和 `LBM3D` 各自唯一的构造接口。P4.2 一次迁移所有调用方及独立消费者，公开头变更后重新编译依赖方。

1. 将 `smagorinsky_cs` 和 `spalding_layer` 从通用推进参数移入模型参数。驱动在 `SolverParameters` 后显式接收 `PhysicsParameters`，层构造统一为 `LBM3D(nu, physics, definition, geometry, layout)`。删除相应标量入口。
2. [SolverInput](Application/SolverInput.H)保存规范化选择。预检、计时校验与断点均使用原选择，特别是显式零值。应用装配只派生一次执行参数。
3. 分层入口在创建层前检查单层限制。每层校验黏度、实际几何及海绵数据。公开头、安装清单、依赖检查与独立消费者同步更新。

### 3.3 输入及续算身份

下表仅适用于现有固定域。拟议的具名装配先对整套配置校验模型选择，再逐区核对实际支撑。无固体区域不能套用单个固定 STL 包的曲面校验。单层转子另按[分项验证要求](LESAndSlidingInterface.md#分开验证静态多体与旋转域的-eb2-接入)评审。

| 用户选择 | 执行选择 | 必须保留的行为 |
|---|---|---|
| 缺省或 `laminar + resolved` | 分子松弛，无壁面反馈 | 模型标识为空。保留案例包已要求的 EB2 采样和保护 |
| `smagorinsky` 且显式 `Cs=0`，`resolved` | 分子松弛 | 仍保留 ` smagorinsky=v1 cs=0 wall=resolved`，不能从实际执行类型反推断点身份 |
| 正 Cs，`resolved` | 局部松弛 | 与现有 Type II 海绵不兼容 |
| 正 Cs，`spalding` | 局部松弛与平壁采样 | 只接受完整单层平直通道，x/z 周期、y 双无滑移壁，采样层从 1 到 y 向格数的一半 |
| 正 Cs，`eb_spalding` | 局部松弛与最细层 EB2 反馈 | 固定分层 STL，核对采样和保护记录，禁用平壁采样层参数 |

用户配置中的 T16 用模型选择校验 `laminar + resolved`，显式零系数的 Smagorinsky 仍不允许进入计时。保持现有 [T17 主机检查](../Tests/Core/final_state_contract.cpp)中的文本顺序、空格、版本和 17 位精度要求。分层检查继续使用 `coarse_fine=chen2006_v1`。现有标识保持原样，新增模型单独声明稳定名称、算法版本和参数。本轮沿用 V23 案例包与现有断点布局。需要历史量的模型，先定义分布式写入、所有权变化下的恢复和版本升级，再决定能否接入。

## 4. 两个受限的计算接口

### 4.1 局部松弛

沿用现有 [CellCollision](LBM3D/Collision.H) 的调用约定。下列为接口示意，`Real` 表示 `amrex::Real`。主机函数选择一个具体类型并调用一次现有启动函数。设备函数是该类型的只读成员。

```cpp
template <typename Launch>
void DispatchRelaxation(Real tau0, RelaxationParameters const& parameters,
                        Launch&& launch);

struct ExampleRelaxation {
  Real tau0;

  template <bool Forced>
  AMREX_GPU_DEVICE AMREX_FORCE_INLINE Real
  EffectiveTau(Real const* incoming, Moments const& moments,
               int const* cx, int const* cy, int const* cz,
               amrex::GpuArray<Real, 3> const& impulse) const noexcept;
};
```

- 每层继续由核心根据 `dt = h` 计算 `tau0 = 0.5 + 3 * nu / h` 和 `impulse = dt * F`。主机将本层分子松弛时间与系数组合为可按值捕获的具体策略。禁止跨层缓存首层的 τ。
- `incoming` 是本格按物理方向解码的 19 个 FP64 分布值。方向数组只读。核心已在碰撞时刻完成半步力或海绵宏观量修正。策略可用冲量计算所需应力，禁止再对速度施加半步力。仅在 `Forced && !Sponge` 时传入真模板实参。
- 策略只返回有限且大于 0.5 的有效 τ。现有 BGK、Guo、Type II 源项、写回顺序和 FP32 偏差编码留在核心。不得以静默截断改变旧公式。现有模型的适用性检查保留在启动阶段。
- AA 的各工作批次和 IBM 的 `PhysicalPopulationReader::WithRelaxation` 共用拟议的 `RelaxationDispatch.H`。统一通过模型参数派发。IBM 继续调用 `ReadPostCollisionCell` 复用同一碰撞，不另写近似公式。该重算仍只允许无海绵的层。
- 在创建读取器时按值复制本层的紧凑参数，连同当时的 AA 奇偶状态一起使用。旧态读取器和开放边界使用的步后读取器都要迁移。异步读取须在下一次推进前结束，禁止捕获指向临时计划的指针。

### 4.2 标量壁面律

当前通过 [WallLaw.H](LBM3D/WallLaw.H) 中两个类型别名做编译期绑定。下方回调展示未来多个生产模型的分派接口。主机在采样内核启动前选定壁面律，设备侧只调用 `law.Solve(...)`。现有 [SpaldingLaw](LBM3D/Spalding.H) 的静态函数可以直接通过对象调用。若分离 `WallShear` 的声明，原头文件仍导出该类型。

```cpp
template <typename Launch>
void DispatchWallLaw(WallLawParameters const& parameters, Launch&& launch);

struct ExampleWallLaw {
  AMREX_GPU_HOST_DEVICE WallShear
  Solve(Real speed, Real distance, Real nu, Real rho) const noexcept;
};
```

输入为切向相对速度大小、采样距离、分子运动黏度和密度。输出仅有 `friction_speed`、`stress_magnitude`、`converged`。未收敛时由采样器沿用原有定位和报告路径。错误信息由主机附加实际模型名，保留失败位置，避免将其他模型误报为 Spalding。壁面律不决定法向、受力方向、限幅、面积权重、通信或写入目标。

| 调用方 | 距离与黏度采用同一单位制 | 采样器继续负责 |
|---|---|---|
| `ChannelWall` | `(sample_layer - 0.5) * h` 和输入的无量纲 ν | 旧态采样、两侧切向分量、跨块复制和反弹修正 |
| `CurvedWallSampler` | 最细层格距为单位的采样距离和 `(tau0 - 0.5) / 3` | EB2 插值、切向投影、跨分区采集、保护约束和反馈所需数据 |

`PlanarWallParameters` 持有采样层和壁面律参数。`EbWallParameters` 持有曲面反馈所需的壁面律与采样要求。后者由表面适配器传入 IBM，继续在实际分区上核对 `wall_sampling` 和 `wall_guard`。关闭壁面律时不创建反馈资源，固定 STL 的基本反射输运照常执行。

**案例包采样与求解反馈分别决定。** [反射输运模块](IBM/ReflectedTransportCorrection.cpp)根据本次分区读到的块记录确定采样模式，无本地壁面块的 rank 仍参加原有集体判定。主机上的可选 `eb_wall` 只表示请求反馈。沿用[现有输入语义](../Examples/InputNames.md)，按下表组装，不从 `resolved` 推断是否需要采样。

| V23 包记录 | 无反馈请求 | 请求曲面反馈 |
|---|---|---|
| 普通反射或只含保护 | 执行对应反射和保护，不建曲面采样器 | 拒绝，指出缺少的采样或保护记录 |
| 采样和保护均有 | 继续用现有 Spalding 计算目标并检查，保留原摘要，不向流场反馈 | 按所选壁面律计算目标，检查后进入原反馈路径 |

预检与运行共享模型组合和包约束。按现有路径在读取实际块时核对记录。不得为此在轻量预检中额外读入全场。

### 4.3 固定读写相位

以进入 [AdvanceOneStep](LBM3D/LBM3D.cpp) 时的步号为准，并保留 [AdvanceAA](LBM3D/AdvanceAA.cpp) 原调度。

| 路径 | 覆盖旧态之前 | 碰撞后的相对顺序 |
|---|---|---|
| 无模型的普通网格 | 不挂空修正器 | 继续按原条件重叠计算与 Halo，再执行域外边界 |
| 平壁采样 | `ChannelWall::Sample` | 两种奇偶均在 Halo 完成后由 `ChannelWall::Apply` 写回，保持与 IBM 修正互斥 |
| EB2，旧步为偶 | `Prepare` | `Apply → BeginFill → Finish → 域外边界` |
| EB2，旧步为奇 | `Prepare` | `BeginScatterAA → Finish → Apply → 域外边界` |

固定分层只在最细层的每个实际子步执行表面修正。保持每父步两个子步及 Chen 2006 同步次序。`StepObserver` 只观察完成的步。保留 [PopulationStepCorrection](LBM3D/PopulationStepCorrection.H) 的单一写入约定，不把平壁修正并入该接口。修正器默认整批推进。只有声明 `AllowsOddCollisionSplit()` 的修正器才可在层流奇步使用[现有 Halo 重叠路径](IBM/PARALLEL_SCHEDULE.md#奇步碰撞与同层交换)。旧的自定义修正器沿用默认实现即可。该虚函数变更要求重新编译链接该接口的调用方。无表面修正时保持空指针。固定 EB2 即使关闭壁面反馈也必须保留反射修正器。

## 5. 新模型的改动范围

每个模型族只设一个主机派发入口。局部松弛与壁面律分别使用带类型标记的紧凑参数，封装构造过程，保证标记与载荷匹配。计算内核以具体策略作为模板参数。读取器携带的紧凑参数须可按位复制，仅在主机派发时解释类型标记。配置字符串和可选项留在主机。同一格的局部冲量由本域提供，与 LES 系数分开传递。局部公式不使用虚函数、设备函数指针或逐格模型分支。

一次性迁移完成后，按下表审查一次新增模型的完整差异。

| 位置 | 同类模型可改动的内容 |
|---|---|
| 模型自有文件 | 局部公式、强类型系数、系数合法范围、适用性与单元测试 |
| `Application/ModelOptions` 及对应模型的输入适配 | 键名、默认值、组合规则、包约束、规范化参数、断点标识。每个键只读取一次。新增系数在本模型的解析函数中收集，避免不断增长的公共形参表 |
| 对应族的参数定义与派发头 | 增加一种参数和一个具体策略的对应关系。新增壁面律不改松弛族，反向亦然 |
| 构建、说明与测试 | 安装头清单、模块边界检查、用户配置说明、输入样例、按需回归映射和相应模型测试 |

**迁移后同类扩展应保持不变的文件**包括两个驱动、`SolverParameters.H`、`LBM3D.cpp`、`AdvanceAA.cpp`、`Collision.H`、`PhysicalPopulations.H`、`ChannelWall.cpp`、`PostCollisionCellSampler.cpp`、`CurvedWallSampler.cpp`、`ReflectedTransportCorrection.cpp`、`SurfelRunAdapter.cpp` 和 `Checkpoint.cpp`。Halo、Chen 2006、网格分区、包布局和分布式 I/O 在整个 P4 均保持不变。若接入需要越过这些边界，先说明多出的数据依赖与时序要求。

新模型随发布版本编译。部署后，用户在既有配置文件中选择已编入程序的模型，无需为不同算例重新编译。本轮不引入动态库装载、通用模型基类或新的用户配置层级。

## 6. 实施顺序和退出条件

每步单独审查、验证并提交。先固定基线行为，再替换一个入口。若某步失败，撤回该步，保留前一步已验证的实现。每次替换同步移除已退役的入口和调用。

| 阶段 | 本步改动 | 进入下一步前应取得的证据 |
|---|---|---|
| **P4.1　固定模型选择** | 先补输入与标识对照。仅调整 `Application` 的 `ModelOptions`、`SolverInput` 和直接调用者。保存规范化选择，集中生成现有字段。维持原驱动签名 | 配置与原生参数同义，缺省、显式零、缺项、非法组合、平壁采样层和 T16 限制逐项核对。T17 对照标识文本，T83 按需核对预检，T75 对照默认路径跨分区续算 |
| **P4.2　统一执行参数** | 引入只读计划与显式模型参数，统一驱动和层构造入口，保留现有计算公式 | 独立消费者仅用新接口构建。核对执行参数、分层限制及安装头闭包。T10、T08、T27 核对默认推进 |
| **P4.3　统一松弛派发** | 一次迁移 AA、两处读取器构造和 IBM 重算。移出 `Collision.H` 中的具体模型选择。保留碰撞表达式和原有模板实参 | T08、1000 步 `lbm3d_aa_double_buffer_contract`、`lbm3d_step_correction_contract`。按影响补 T27、T28 结构及极薄补丁、T34 固定表面逐位检查。核对默认模型在体积力开启和关闭时的结果 |
| **P4.4a　平壁接入** | 分离标量壁面律和几何采样。保留 `ChannelWall` 的施加时点及既有公开校验入口 | T13、T23 检查默认壁面及逐面边界。单独编译壁面律接口样例。确认关闭路径无壁面采样资源 |
| **P4.4b　曲面接入** | 将表面适配器对具体模型名的判断替换为可选曲面参数。由反射修正器将采样所需的壁面律传给曲面采样器 | 主机测试覆盖采样与反馈组合。T33、T34、T71 默认模式核对固定 EB2 反射和跨分区结果。保留最细层每个子步的读写顺序 |
| **P4.5　验证扩展成本** | 在隔离的验证目标中分别接入一个返回分子 τ 的样例和一个有确定返回值的壁面律样例。验证构建之外不注册样例 | 对照 P4.4b 后的基线，分别检查两次差异。实际实例化 AA 与 IBM 的松弛调用，以及平壁与曲面的壁面律调用。检查安装包、默认配置与模型名列表均未混入样例 |

### 验证范围

- P4.5 的验证目标在主机派发时检查选中的具体类型和收到的参数，再编译对应的设备调用。即使样例与分子策略返回相同 τ，误走默认分支也必须使测试失败。两次接入分别对照同一提交检查受保护文件的差异。
- 以 `Tools/plan_regression.py --core-only` 按实际变更选测，上表列出重点。核心计算保持静态网格、`laminar + resolved`，球体不超过 D96。先复用原有输入和可执行文件。核心求解所用包关闭 `surface.eb_wall_sampling`，避免触发隐式壁面目标计算。非默认模型在主机侧检查参数、身份及拒绝条件。[T71](../Tests/Preprocess/T71_eb_gpu.py) 的 `--wall-sampling` 和 `--wall-feedback`、模型专属求解及续算由对应模块另行验证，未运行时单列待验证。
- 用相同依赖、构建选项和算例分别构建并比较基线与候选的默认路径，覆盖奇偶步、单层与分层、固定表面和跨分区续算。能逐位比较的状态沿用原判据。涉及生产路径时同时检查关闭测试钩子的构建。
- 对派发和读取器变更，记录读取器大小、CUDA 参数及寄存器占用、溢出、内核启动次数和峰值显存。默认路径不得新增常驻场、Halo 消息、全局等待或全场读写。按影响使用 T74、T81 核对实际分区通信和存储。影响推进性能时按既有 T16 口径检查，128 档仅参考，256 和 512 档按原门槛判断。
- 本轮只形成接口与迁移设计。实施从 **P4.1** 开始，第一步不修改驱动、碰撞、IBM 或并行调度。核心专项通过和启用特定物理模型后的工程验收分别记录。
