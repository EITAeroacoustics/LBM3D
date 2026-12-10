# LBM3D 求解器

求解器构建要求三维 CUDA、MPI、双精度 AMReX；既有 TGV 与方管物理验收基于二阶平衡态构建，当前三阶平衡态变更须重新验证受影响的物理结论。问题无关的数值核心采用 D3Q19、三阶平衡态、BGK 和原地 Alternating Access（AA），支持均匀体积力以及静止无滑移壁面与周期面的组合。固定 2:1 局部加密的 V10 路径用于全周期无 Surfel 场；V13/V14/V15/V17 在稀疏层级的最细层支持固定凸体 Surfel 反射输运，V15 增加 y/z 开放远场，V17 增加 L0 六面稀疏缓冲；球体物理尚未验收。求解器通过 AMReX 的 `ParallelFor`、`amrex::Gpu` 和 `MultiFab` 接口执行 GPU 计算与数据管理。

三阶平衡态采用 [Ribeiro 等《Blade-resolved and actuator line simulations of rotor wakes》式 (7)](https://doi.org/10.1016/j.compfluid.2024.106477) 在 D3Q19 的格子声速平方 `1/3` 下的展开：在原二阶式上增加 `+4.5(c·u)^3−4.5|u|²(c·u)`。初始化与碰撞共用 `Equilibrium()`，入口／出口按同一平衡态的对向差重建未知分量；不另设二阶运行分支。

## 模块与数据流

| 模块 | 职责 |
| --- | --- |
| `Solver/Driver.*`、`FixedHierarchyDriver.*`、`RunControl.*` | 单层与固定多层运行入口分别编译并导出；共用不导出的内部运行控制，固定层级递归子步 |
| `Application/SolverInput.*`、`PackageSpongeMode.H`、`PackageSpongeInput.*` | 分别读取通用运行参数、判定案例包的缓冲数据形式、读取旧宽度缓冲的运行强度；不编入核心库 |
| `Solver/SolverParameters.H` | 核心与 Driver 接收的运行参数值类型；独立案例可直接构造 |
| `Application/PackageInitialState.*` | 把单层或分层案例包的宏观初态、边界和体积力转为核心的 `CaseDefinition`，细层不重复施加 L0 缓冲层 |
| `Application/run.cpp`、`RunSinglePackage.*`、`RunRefinedPackage.*`、`RunDiagnostics.*`、`StateMetrics.*`、`StateSummary.*`、`SamplePlane.*`、`SamplePoints.*` | 程序入口读取案例包并分派单层或多层运行；各运行适配层选择映射、调用 Driver 并按需输出诊断 |
| `Solver/CompositeMetrics.*` | 供多层案例和验证程序调用的复合质量、动量与动能归约 |
| `Tests/Core/StateStream.*` | 仅在验证构建中向 FIFO 输出有效区分布函数存储字节，供逐位测试使用 |
| [`Preprocess/`](Preprocess/README.md) | 选择案例、构造固定网格、生成四分量初态及静态几何并写出案例包；功能边界和使用方法见专用说明 |
| `Preprocess/PreprocessGrid.*` | 读取稀疏布局作为 L0 块来源，或构造 AMReX 基础网格与矩形加密层级，并分配网格块 |
| `Preprocess/SurfelGeometry.*`、`SurfelFluidCells.*`、`SurfelPackageWriter.*` 等 | 生成球面静态几何、凸体流体格记录和反射输运计划 |
| `Model/PhysicalConditions.H` | 前处理、案例包与求解器共用的边界条件和均匀体积力值类型；求解器核心直接引用该契约 |
| `Case/CaseData.H`、`SurfelData.H`、`ReflectedTransportData.H` | 案例初始宏观状态及 Surfel 静态几何值类型，供前处理、案例包和 IBM 使用 |
| `CaseIO/CasePackage.H`、`CasePackageWriter.H`、`SurfelPackage.*`、`SurfelBoxWriter.*`、`ReflectedTransportPackage.*`、`ReflectedTransportMerge.*`、`ReflectedTransportBoxWriter.*` | 案例包格式与分布式 I/O；读取头文件提供包内几何和推荐映射，写入头文件提供前处理所需的四分量初态与静态记录接口 |
| `LBM3D/LBM3D.*`、`LBM3D/InitializeState.cpp` | 物理参数、网格和状态分配、案例初始化调用与宏观初态转换 |
| `Application/LegacySpongeField.*` | 将旧案例包的入口／出口宽度与运行强度转换为 L0 稀疏强度场；核心初始化时校验场，碰撞只读取系数 |
| `Model/SpongeData.H`、`CaseIO/SpongePackage.*` | 定义贴边缓冲区、重叠强度与稀疏块布局；案例包按本次 rank 映射读取预计算强度场 |
| `Model/D3Q19.H`、`LBM3D/Equilibrium.H`、`LBM3D/Moments.H` | Surfel 静态输运计划与求解器共用的固定速度集、求解器内的平衡态和格点宏观量 |
| `LBM3D/PhysicalPopulations.H`、`PopulationStepCorrection.H` | 只读物理分布函数访问、按需宏观量计算及问题无关的单步接口修正点 |
| `LBM3D/Forcing.H` | 半步动量修正和 Guo 力项 |
| `LBM3D/AAWorkPlan.*` | 初始化时记录本地缓冲块；首次使用相应推进路径时按 Halo 依赖生成奇偶步 GPU 格点分组，后续复用 |
| `LBM3D/AdvanceAA.cpp` | AA 奇偶步碰撞与流移；按需加入 Guo 力项，仅在稀疏缓冲格点加入 Type II 吸收项 |
| `LBM3D/HaloExchangePlan.cpp`、`HaloExchange.cpp`、`HaloExchange.H` | 前者从 AMReX 通信标签建立紧凑分量和 AA 依赖计划；后者执行每步的打包、主机暂存、MPI 收发及本地拷贝 |
| `LBM3D/WallBoundary.*` | 物理壁面链接计划、AA 奇偶步的静止无滑移回弹 |
| `LBM3D/OpenBoundary.*` | x 向入口／出口的缺失分布函数重构及 y/z 远场侧面的 AA 状态重构 |
| `Application/LegacySpongeProfile.H`、`LBM3D/EquilibriumSponge.H` | 分别定义旧宽度包的强度参数与 x 向剖面，以及碰撞时的 Type II 平衡态吸收项和参考态 |
| `LBM3D/CaseDefinition.H` | 求解器直接初始化接口，组合初始条件、边界、均匀体积力和可选稀疏缓冲强度场 |
| `LBM3D/GridLayout.H` | 必需的案例网格块与本次运行的块到 rank 映射；核心只消费已构建的网格布局 |
| `LBM3D/InitialStateWriter.H` | 将给定宏观状态或案例包初态转换为 D3Q19 平衡分布函数 |
| `Refinement/CoarseFineBoundaryPlan.cpp`、`CoarseFineBoundary.cpp`、`VolumetricTransfer.H` | 前者建立固定 2:1 层间壳层与方向路由，后者执行逐方向守恒体积拆分／合并；暂存只占界面面积级内存，奇步限制回粗层采用一次批量跨 rank 拷贝 |
| `Benchmarks/TGV3D/` | TGV 初始场定义、输入与调用生产程序的回归脚本 |
| `Benchmarks/SquareDuct/` | 方管初始场定义、输入与解析剖面测试脚本 |
| `Benchmarks/SquareDuctScaling/` | 复用方管定义，只测试 y 向强弱并行扩展效率 |
| `Benchmarks/Refinement/` | 两层与四层的界面、全细参考、1／2／4 卡位级及容量／纯推进验收 |
| `Benchmarks/RefinedSphere3D/` | V13～V17 固定最细层 Surfel、x 向开边界及可选 y/z 开放远场的多卡数值门槛、Re=250 载荷与近壁诊断；V13 D48 四层和 D96 五层候选的网格、界面敏感性检查 |
| `IBM/ReflectedTransportCorrection.*`、`ReflectedPopulationGpu.*` 等 | 固定无滑移 Surfel 的反射目标输运、跨 rank 路由、AA 槽写回及体积加权质量诊断；仅挂接于固定层级的最细层，数值模型尚未物理验收；`ibm.load_interval` 按需输出流体对物体力和力矩 |
| `Benchmarks/Sphere3D/` | 球面三角剖分和 V8 单层均匀流入口／出口回归 |

源码依赖按“依赖方 → 被依赖方”表示：`Preprocess → CaseIO／Case／Model`，`CaseIO → Case／Model`，`LBM3D → Model`，`Refinement → LBM3D`，`Solver → LBM3D／Refinement`，`IBM → LBM3D／Case／Model`，`Application → Solver／LBM3D／CaseIO／IBM／Case`。构建目标中，`lbm3d_solver` 包含单层 Driver 与 LBM3D 核心；`lbm3d_hierarchy` 包含固定层级 Driver、复合诊断和层间接口，并依赖 `lbm3d_solver`。`lbm3d_ibm` 依赖单层核心，生产程序显式链接层级目标与案例包读取目标。

CUDA 安装包导出 `LBM3D::solver`、`LBM3D::hierarchy` 和 `LBM3D::caseio`，不安装案例包写入及反射输运合并头文件；CPU 前处理安装包另导出 `LBM3D::caseio_writer`，编入静态记录写入和反射输运片段合并。单层案例链接 `LBM3D::solver`，固定层级案例链接 `LBM3D::hierarchy`。`lbm3d_ibm` 保持源码内的独立目标，由生产程序和验证目标使用；球体物理验收前不将其候选接口作为已安装的稳定库接口。

`Case` 的 Surfel 和反射输运头文件只定义共享数据，磁盘读写留在 `CaseIO`；`Preprocess` 不引用数值核心。`LBM3D` 不读取案例包，也不调用 `Refinement` 或 `IBM`；固定层间接口通过 `LBM3D` 的 `friend` 权限访问 AA 存储并刷新 Halo，由 `Solver/Driver` 调度。`Application` 将案例包转换为核心的网格、初态、边界与体积力输入。

案例包读取方包含 `CasePackage.H` 并链接 `LBM3D::caseio`；前处理写入方包含 `CasePackageWriter.H` 并链接仅在 CPU 前处理构建中提供的 `LBM3D::caseio_writer`。前处理头文件路径与 OpenMP 编译要求由写入目标提供，不挂在只读的 `caseio` 目标上。例如前处理调用 `WriteCasePackage(directory, geometry, macro_field, boundary, body_force, blocking_factor, max_grid_size, save_mapping)`，求解器调用 `ReadCasePackage(directory)` 和 `ReadLevelInitialMacros(directory, level, macro_field)`；两侧共享磁盘格式和内部校验，读写主体分别位于 `CasePackage.cpp` 与 `CasePackageWriter.cpp`。

反射输运前处理可包含 `ReflectedTransportMerge.H` 与 `ReflectedTransportBoxWriter.H`：先调用 `MergeTransportSourceFragments(fragments, cell_size)`，将结果填入所属块的 `ReflectedTransportBoxData::sources`，再调用 `WriteReflectedTransportBox(directory, std::move(box))`。求解器只包含 `ReflectedTransportPackage.H` 并调用 `ReadReflectedTransportBox(directory, level, box_id)`。

公共头文件按接口所需包含：`Driver.H` 提供运行控制入口，`LBM3D.H` 提供状态与单步接口；两者只声明物理分布函数读取器和单步修正类型。`RunControl.H` 只供 Driver 实现使用，不随安装包导出。调用 `MakePhysicalPopulationReader()` 并使用返回值时显式包含 `PhysicalPopulations.H`；实现自定义单步修正时显式包含 `PopulationStepCorrection.H`。核心向修正器的 `Prepare()` 和 `Apply()` 传入同一个全局步奇偶标记，修正器不自行推断 AA 相位，因此可以从任意步开始挂接。`Prepare()` 返回前须完成对旧状态的 GPU 读取，`Apply()` 返回前须完成槽位写入；求解器随后会覆盖旧值或启动 Halo。Halo、壁面和开边界头文件与实现同放在 `LBM3D/`，不随安装包导出；案例程序无需包含它们。

固定分层的 Driver、复合指标和截面接口统一接收 `BoxArray` 表示每层子区域在父层坐标中的实际覆盖范围；单个矩形区域也用只含一个 `Box` 的 `BoxArray` 表示。

`ReadCasePackage()` 校验包版本并解析层级。V13～V17 Surfel 包始终包含逐层流体体积和质心记录；V10 无 Surfel。调用方可根据 `has_surfels` 读取这些记录，无需在业务代码中判断版本字符串。例如：

```cpp
auto package = lbm3d::ReadCasePackage(directory);
if (package.has_surfels) {
  int level = 0;
  auto mapping = lbm3d::SelectLevelMapping(package, level);
  auto fluid_boxes =
      lbm3d::ReadRefinedFluidBoxes(directory, package, level, mapping);
}
```

推荐映射只在 rank 数和逐 rank 硬件签名均匹配时采用；求解器日志的 `CASE PACKAGE mapping=... reason=...` 说明选择原因。当前 CPU 前处理写入 CPU 签名，因此其推荐映射在 CUDA 求解器上会回退为 AMReX 重新分区；该映射仍可作为案例包的历史记录。

前处理的功能、职责边界、CPU/OpenMP 构建、输入选项和案例包使用方法集中在[前处理说明](Preprocess/README.md)。它生成初始宏观场和静态几何，求解器读取案例包后独立解析黏度与停止条件。前处理各 rank 只写自己拥有的网格块；现有球面几何仍在每个 rank 完整生成，跨节点分布式几何读取尚未实现。

前处理后端、阶段计时、写盘和内存试验保存在 [RefinedSphere3D 测试记录](../Benchmarks/RefinedSphere3D/README.md)及同目录的 JSON 记录中。历史单节点对照确定当前采用 MPI+OpenMP CPU 前处理；多节点共享文件系统和更大几何规模仍需验收。

`Driver::Run()` 启动单层初始化并控制步数、物理时间和壁钟时间；单层网格块须填满 `Geometry.Domain()`，构造时即检查覆盖，避免不完整的单层布局触发初态生成或分布函数分配。`FixedHierarchyDriver::Run()` 对固定层级使用同一运行控制，在一个父步内递归推进每个子层两步；L0 须填满计算域，细层可只覆盖部分区域。分层 Driver 构造时检查无体积力、相邻层 2:1 时间步、完整八子格覆盖和父层两格守护，并要求细层 `Geometry.Domain()` 等于父层索引域的 2:1 加密，物理边界与周期性逐轴一致，使错位布局在设备分配前失败；直接构造 `CoarseFineBoundary` 也执行同一几何检查。一个 Driver 只运行一次，独立重算需创建新实例。`LBM3D::AdvanceOneStep()` 只推进一步，且须在初始化完成后调用；AA 奇偶步实现是求解器私有步骤。每个 `LBM3D` 实例只管理本层 AMReX level 0 的分布函数，固定层级由 `FixedHierarchyDriver` 组合。求解器的初始化回调须通过 `InitialStateWriter` 恰好填充一次：独立案例调用 `Fill()`，包启动时读取宏观场并调用 `FillFromMacroField()`；两条路径均由核心生成 D3Q19 平衡态并编码存储值。普通案例不创建整场宏观量副本。包启动时，求解器入口从 `Header` 构造各层几何与网格配置，在初始化回调中按本次映射分布式读取本 rank 的四分量宏观场；编码完成后释放该层暂存场。

`Moments` 是碰撞与诊断使用的核心内部值类型。独立案例的 `InitialStateWriter::Fill()` 回调只需返回具有 `rho`、`ux`、`uy`、`uz` 字段的宏观状态；[安装包单层示例](../Tests/PackageConsumer/main.cpp)展示了这一接口。

`LBM3D`、`Driver` 和 `FixedHierarchyDriver` 的构造接口都要求调用方提供 `GridLayout`。核心在构造时检查块非空、互不重叠且位于几何域内；声明覆盖整域时还检查完整覆盖。映射须为每个块指定一个当前 MPI 作业内的 rank，核心在设备分配前检查块数和 owner 范围。`FixedHierarchyDriver` 根据层级自行设定覆盖语义：L0 必须填满几何域，细层允许局部覆盖，调用方只需提供块和映射。生产入口直接使用案例包中的块及本次选定的 `DistributionMapping`；自行集成时可参考 [单层安装包示例](../Tests/PackageConsumer/main.cpp)和[固定层级示例](../Tests/PackageConsumer/hierarchy.cpp)。网格生成与 rank 分配属于调用方，核心不接收 `AmrInfo`，也不重新生成块。

求解器初始化时先在所有 rank 汇总无效初态格点数，再向调用方抛出含格点数的 C++ 异常；初始化失败的实例不能继续推进或重新初始化。生产程序入口捕获运行异常，报告出错 rank、案例包路径和原因，并通过 AMReX 终止整个 MPI 作业，避免其余 rank 停在后续集合通信。

求解器常驻一份 19 分量分布函数场和一层 ghost，不常驻整场密度或速度。每个格点在碰撞时计算 FP64 宏观量；质量、TGV 指标和最终摘要从分布函数按需归约。AA 偶步在本地反向存储碰撞结果并填充 ghost，奇步从邻居读取、向邻居位置散布，再把 ghost 中的新值送回拥有有效单元的进程。域外边界在 Halo 完成后处理：静止壁面偶步将出界链接的存储值复制到壁面 ghost，奇步将 ghost 中的值复制回有效单元的反向分量；入口／出口按当前 AA 奇偶步重构缺失的物理分布函数，并写入相应 ghost 或有效槽。完成步数决定物理方向解释，无第二份分布函数场。

单层 CSV 与复合层级 VTK 截面都按 64 行分块生成并归并，只保留当前块的主机与 GPU 暂存；复合 VTK 的密度、速度、层级数组依次生成，因此截面会扫描三次。截面只在请求时输出，不计入纯推进计时。

内核对每个格点先读齐 19 个输入，再写碰撞输出。偶步的读／写地址集合分别为 `(x,q)`／`(x,opposite(q))`；奇步分别为 `(x-c_q,opposite(q))`／`(x+c_q,q)`。由 `c_opposite(q)=-c_q` 可知每个格点两集合相同，且不同格点对同一槽位各有唯一写入者；`T10_lifecycle_contract.py` 的槽位契约和 `T11_mpi_bitwise.py` 的整场比较共同检查该假设。D3Q19 没有三轴同时非零的方向，因此紧凑 Halo 需要面和棱的数据，不需要角点分布函数。偶步后的 Halo 是反向槽位的正向 ghost 填充；奇步后的 Halo 是把已写入 ghost 的正向槽位反向散布到拥有者有效区，不能视作又一次完整 ghost 填充。

`LBM3D::MakePhysicalPopulationReader()` 返回 GPU 可用的只读读取器；读取器仅由求解器创建，调用方无需提供设备指针或 AA 相位。完成步数为偶数时从本格点的第 `q` 个存储分量读取，奇数时从上游邻居的反向分量读取；两者都由核心还原为 FP64 物理 `f_q`。读取器捕获当前 AA 奇偶状态，仅在下一次 `AdvanceOneStep()` 前有效；异步诊断应在推进前完成，之后重新获取读取器。它按需计算密度和物理速度；有力时速度采用半步动量修正 `u=(Σ_q c_q f_q+dt F/2)/ρ`。初始化时，核心相应地把案例给出的物理速度转换为存储分布函数的原始动量。碰撞平衡态与 Guo 力项均使用物理速度。诊断不分配宏观场。原始 `DistributionState()` 仅作为归约所需的存储容器，不能直接把其分量当成物理方向。

IBM 稀疏采样器使用读取器的 `ReadPostCollisionCell()` 重算整格点 BGK／Guo 碰撞后的分布函数；采样不写入求解器状态。该接口不读取额外碰撞源的系数，调用方必须保证采样格点没有海绵层等附加源。当前最细层不施加 L0 的 Type II 缓冲层，因而采样与该层的实际碰撞一致；若以后允许 Surfel 与缓冲区重叠，须同时扩展采样器与验证。

`HaloExchange` 在构造时使用 AMReX `getFB(IntVect(1), periodicity)` 获取分块交叠和进程归属，按 D3Q19 方向裁剪并缓存固定通信计划；每步交换只读取该计划并使用预分配缓冲。正向填充与反向散布共用 `Begin/Finish`，单卡本地拷贝也走该入口；MPI 缓冲只装需要的分布函数值。交换器从段和方向分别推导 AA 偶步、奇步的远端发送生产者及其补集，并在建计划时检查反向散布对同一有效格点、同一分布函数分量的写入目标不重叠；检查表与依赖区域只为本 rank 的网格块建立。网格块到 MPI rank 的分配由 AMReX 决定；当存在远端交换且可用 GPU 流至少两条时，先碰撞远端生产者并打包，再将设备到主机的暂存与其余格点碰撞排入不同 GPU 流。`Finish` 发起非阻塞发送、等待接收并启动主机到设备的暂存；其余碰撞完成后才做本地拷贝和接收解包，以保持 AA 的读写顺序。计划缓存 FAB 地址，因而在其生命周期内不能重新定义对应分布函数场。AMReX 普通 `FillBoundary` 无法按该界面的实际方向裁剪分量，现保留专用交换器。当前不支持 `BL_USE_TEAM` 共享 FAB 配置，构建时会明确报错。

SquareDuctScaling 性能脚本以 `lbm3d.timing=1` 启用同步计时，只覆盖第 11～60 步的完整数值推进，不含初始化和输出。若运行在第 60 步前结束，求解器报错并指出计时窗未完成。强弱扩展以单卡时间为基线，报告 2、4 卡的单步时间与效率；TGV3D 承担数值回归和单卡容量测试，不做强弱扩展。`Driver` 只控制完整单步。

纯单步计时要求 `lbm3d.metrics_interval=0`、`lbm3d.wall_time_limit_s=0` 和 `lbm3d.progress_interval>=60`；若案例包含 Surfel，`ibm.load_interval` 还必须为 0 或大于 60，避免第 11～60 步的测量窗包含诊断归约、壁钟同步或步数日志。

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

## 并行案例包

`case.kind=sphere_static` 在稀疏固定层级的最细层生成固定凸球面的 V13/V14/V15/V17 静态 Surfel 与反射目标计划。输入包含 `sphere.radius`、可选的 `sphere.subdivisions`、球心、初始速度及 x 向入口／出口设置；要求 `refinement.layout_file` 提供多层稀疏矩形块。包可用不同 rank 数重新映射。T33 检查分布式写读和几何，T34 检查 0／1／2／10 粗步的整场逐位一致。

均匀场前处理可用 `case.boundary_x=inlet_outlet`、`case.ux/uy/uz` 及 `case.outlet_rho` 验证 x-low 远场速度特征入口和 x-high 固定密度出口。入口瞬时法向速度满足 `u_x+c_s(ρ/ρ₀−1)=u_∞`，其中 `c_s=1/√3`；入口横向速度取给定值。出口非交线格点在固定密度 `ρ₀` 和紧邻内部格点速度下重建全部 19 个平衡态分布函数；与侧面相交的格点则只补齐缺失方向，不额外强制局部密度。出口重建会去除局部非平衡部分，属于耗散较强的待物理验收边界。`T24_open_boundary.py` 检查 V8/V9 均匀流的 AA 奇偶步、多卡逐位一致性和长步数混合边界稳定性；球体的同类边界通过 V13/V14/V15 分层包使用，物理精度仍需单独验收。

V8 在 V7 开边界参数之后保存 `sponge_width_cells`。均匀场可设置 `case.sponge_width_cells`。V13/V14 球体案例在 L0 应用入口／出口缓冲，首个细层 patch 与缓冲层至少隔一个 L0 格；V14 可分别记录两端宽度。普通周期和静止壁面案例不使用缓冲层。

设置 `case.boundary_y=far_field` 和／或 `case.boundary_z=far_field`，并将相应 `geometry.is_periodic` 分量设为 0，可启用成对开放侧面；单层包写 V9。球体案例使用 `sphere.side_far_field=1` 开放 y/z 四面、`geometry.is_periodic=0 0 0`，写 V15 稀疏包。侧面仅将流移后缺失的入域方向设为给定远场 `ρ₀,u∞` 的平衡态，保留其余方向；相交的开放面由单独的交线步骤按同一规则补齐。该方法属于[平衡态边界重建](https://www.sciencedirect.com/science/article/pii/S0045793014002461)，不是特征无反射条件。V9/V15 的侧面没有预计算缓冲层；V17 可按各侧面厚度设置。`lbm3d_far_field_response` 在 x 周期的网格上用真正的 y 面稀疏强度块，检查匹配远场参考态保持不变、改变参考密度后受影响截面产生响应，并检查负强度被拒绝。波反射、侧面距离和球体载荷对结果的影响仍需物理验收。直接使用核心 API 时，应成对设置 `definition.boundary.lo[1]` 与 `hi[1]` 为 `BoundaryCondition::FarField`（z 面对应索引 2），设置 `inlet_velocity`／`outlet_density` 作为远场参考，并将相应 `Geometry` 轴设为非周期。

L0 缓冲层参考 [Xu 与 Sagaut 的 Type II 吸收项，式 (24)～(26)](https://arxiv.org/html/1203.6350v1)：保持物理 BGK 松弛时间 `τ` 不变，令 `β=dt χ`、`n=m=1/2`，先从原始矩 `ρ_raw,j_raw` 求 `ρ*=(ρ_raw+βρ∞/2)/(1+β/2)` 与 `j*=(j_raw+βj∞/2)/(1+β/2)`，再逐方向计算 `f_post=f+ω(feq(ρ*,u*)−f)+β[feq(ρ∞,u∞)−feq(ρ*,u*)]`，其中 `ω=1/τ`。有均匀体积力时，代码先将 Guo 半步冲量加入 `j_raw` 再求 `j*`；这一联用方式不属于论文原式的验证范围，仅通过均匀全周期场的离散矩递推测试；当前任何开边界都不能与均匀体积力同时使用。案例包适配层以入口速度和出口密度设置海绵参考态。源码沿用三阶平衡态；论文的稳定性数值及声波表现不能直接用于本项目 D3Q19／三阶平衡态。

`β` 沿缓冲层从内缘向外缘按二次剖面增大，剖面是本项目选择，并非照搬论文式 (34)。对旧式宽度案例包，`lbm3d.sponge_strength` 设置两侧共同最大 `β`，`lbm3d.inlet_sponge_strength`、`lbm3d.outlet_sponge_strength` 可分别覆盖；默认 `0.15` 是待校准候选，`0` 关闭吸收项。宽度仍由案例包决定。没有缓冲宽度的案例不接受这些强度输入，运行日志明确输出 `sponge_mode=none`。Type II 在缓冲层改变质量和动量，属于数值吸收源，不是物理 Guo 体积力；球体载荷与出口距离敏感性仍须验收。旧式宽度和运行强度写入 `LBM_RUN` 日志。

缓冲格点在 BGK 碰撞外逐方向计算远场与局部平衡态之差。V17 案例包可定义六个贴计算域外边界的矩形缓冲层，仅在对应面为开放边界时启用，各面分别设置 L0 厚度和最大强度。同一轴两端的厚度之和须小于该轴 L0 格数；不同轴的缓冲层可在棱和角重叠。前处理按 L0 格点计算 `β(x)=min(sqrt(sum_r β_r(x)^2), max_{r:x∈r} β_max,r)`，并只在受影响格点保存一分量 FP64 稀疏强度场 `SpongeStrength`。所有区域共用入口速度与出口密度给出的远场参考态。每个面的强度从内缘向外边界按二次剖面增加。分层包写入时要求每个海绵区与第一层加密区至少隔一个 L0 格点，因而最细层 Surfel 支撑不会进入缓冲区；`T61_side_far_field_sphere.py --sparse-sponge` 检查越界包被拒绝。求解器按稀疏块与普通格点预先拆分 AA 任务，普通格点仍执行无吸收项的碰撞内核；强度场不参与 MPI halo 交换。V17 的缓冲强度由案例包确定，运行输入不再设置 `lbm3d.*sponge_strength`。V16 使用旧的全局封顶规则，须重新前处理为 V17。稀疏强度场增加受影响格点和任务计划的常驻内存；[D96 四卡对照](../Benchmarks/RefinedSphere3D/v17_re300_d96_legacy_vs_faces_20261210.json)的纯推进计时未显示确定性性能收益，两组缓冲覆盖范围也不同。

核心接收 `CaseDefinition::sponge_strength` 稀疏强度场及其 `sponge_reference` 远场参考态。应用层将旧宽度包的入口／出口宽度及运行强度转换成 L0 稀疏场，或直接读取 V17 案例包的预计算场，并显式把包内出口密度、入口速度作为共同参考态传给核心；细层不重复应用。`Driver` 和 `SolverParameters` 不承载缓冲参数。强度场须由互不重叠的格心块组成，单分量、无 ghost，系数有限且非负；分布函数网格块也须为格心类型，核心在构造和初始化时检查。读取包头时只用各面的定义校验并重建稀疏布局；运行对象不再保留面定义。直接使用核心 API 时，参考态由案例单独指定，不从边界条件推断。当前 V17 案例包写入仍要求 x 速度入口／压力出口；x 周期、仅 y/z 开放面缓冲可通过直接核心 API 提供，尚不能由前处理包保存。`PhysicalPopulationReader::ReadMoments` 与质量、截面输出读取的是存储分布函数的矩（有体积力时含 Guo 半步修正）；Type II 的 `ρ*、u*` 只在海绵格点碰撞时由原始矩和局部强度临时计算，不作为常驻宏观场，也不由该读取接口返回。

V17 包头确定稀疏布局，`SpongeStrength` 文件提供实际计算系数。读取时不逐点从包头重算剖面，因此两个文件须作为同一完整案例包管理，不应混用不同案例的系数文件。

独立案例可先构造设备可访问的单分量稀疏 `MultiFab`，设置 `definition.sponge_strength = sparse_coefficients` 和 `definition.sponge_reference = SpongeReferenceState{rho_inf, {ux_inf, uy_inf, uz_inf}}`，再用 `Driver(parameters, std::move(definition), geometry, std::move(layout))` 启动。每个强度块须完整落在一个本地分布函数块内，块到 rank 的映射也须相同；所有 MPI rank 均须提供该场及相同的参考态，即使本 rank 没有缓冲格点；求解器持有该场的共享指针，运行期间不得修改系数；没有缓冲时所有 rank 均保持该指针为空。核心在初始化时用一次集体规约检查场是否一致提供、系数是否合法，以及初态是否有效。

验证构建显式运行 `lbm3d_equilibrium_sponge_contract` 检查剖面、半步修正和源项矩，以 1／2／4 rank 运行 `lbm3d_equilibrium_sponge_response Tests/Core/inputs_equilibrium_sponge_response` 检查全周期均匀场在无力／有力下前两步的解析密度／动量递推、非均匀场响应、右行入射与左行返回的特征幅值比，并核对等价的旧宽度／预计算稀疏剖面及稀疏／全域零填充系数场在 1／2／10／109／110 步的 AA 存储值逐位相同；`lbm3d_far_field_response` 检查 y 向开放远场与 y-high 稀疏缓冲组合的动态声波响应和负强度拒绝；`lbm3d_multiface_sponge_response` 用两面、三面及六面输入检查重叠区附近高斯小扰动的衰减（输入见球体测试说明）；T62 对六面重叠缓冲执行 0／1／2／10 步 × 1／2／4 卡整场一致性检查，并对三个 rank 无本地海绵块的单面配置执行 0／1／2／10 步 × 1／4 卡整场一致性检查；T24 检查开边界的 AA／多 rank 一致性。正入射声波测试要求两次增加吸收强度均使探针反射幅值比至少降低一个数量级，y 侧面测试要求返回峰值比无缓冲远场至少低十倍，多面测试要求重叠区与后期内侧探针分别降低五倍和三倍；这些属于固定工况回归门槛，小扰动、单探针、限定时间窗的结果不等于频率相关反射率或球体物理验收。

声波测试还输出 `SPONGE_WAVE_SAMPLE`，记录同一截面上 0～30 步的右行入射量及 80～110 步的左行返回量。`python3 Benchmarks/Sphere3D/T63_sponge_reflection_spectrum.py <测试日志> <结果.json>` 对两个 31 点时间窗做相同的 Hann 窗与离散傅里叶变换，报告各频率的返回／入射幅值比和两侧谱幅值。有均匀背景流时，报告分别以 `c_s+u_x` 和 `c_s-u_x` 换算入射、返回波长。默认只在该频点入射幅值达到脉冲入射谱峰值的 1% 时报告比值，其余频点保留原始幅值并将比值设为空；此筛选仅表示脉冲是否激励该频点，不是物理合格阈值。`T64_sponge_wave_sensitivity.py` 对正入射脉冲扫描缓冲厚度、脉冲宽度和背景流；`T65_oblique_sponge_sensitivity.py` 用加倍周期域参照扫描 45° 模态的厚度和强度，并对 0°、约 26.6°、45° 三种名义角度做 1／2／4 rank 对照，详见[测试说明](../Benchmarks/Sphere3D/README.md)。这些都是有限窗诊断；频率分辨的多角度与六面反射率、球体远场距离仍需独立测量。方法参考 [Xu 与 Sagaut 的平面声波／脉冲测试](https://arxiv.org/html/1203.6350v1)及[特征波分解的边界反射测量](https://onlinelibrary.wiley.com/doi/full/10.1002/fld.5160)，不直接套用其模型或阈值。

斜入射频谱诊断可运行 `T66_oblique_sponge_spectrum.py`。该脚本默认观测 220 步，可用 `--last-step 440` 或 `880` 延长时间窗；频谱工况使用更长的周期参照域，避免参照波绕回探针。[参照域复核](../Benchmarks/Sphere3D/v17_oblique_reference_window_20261210.json)发现旧 128 格参照域污染 220 步记录。[880 步诊断](../Benchmarks/Sphere3D/v17_oblique_long_window_20261210.json)另记录最后 50 步峰值比例，显示斜入射返回波仍在振荡；单个末点幅值不足以判断衰减完成。有限窗比值不是宽频反射率验收。

V10 保存固定嵌套、逐级 2:1 的局部加密层级。`refinement.n_levels` 包含粗层，例如 4 表示 L0～L3；`refinement.level1.coarse_lo/hi` 指定 L0 上由 L1 覆盖的闭区间，下一层的坐标则属于其直接父层。每个子区距父层有效区域至少两父格。前处理按层生成并验证四分量宏观初态，使用 `VisMF` 写 `InitialMacros`、`InitialMacros_1` 等文件，全部完成后才写 `Header` 和 `Complete`。每层可独立保存推荐块映射；求解器按本次 rank／GPU 环境选择映射并分布式读取。V10 目前只用于全周期、零体积力、无 Surfel 的静态矩形子区；不支持运行中重网格化，也不把层级网格与 AMReX 内建 AMR 时间推进混用。四层 TGV 的精度与补丁尺寸关系见[加密验收说明](../Benchmarks/Refinement/README.md)。

V13/V14 沿用逐层初态和推荐映射，在最细层按块保存静态 Surfel、流体格体积／质心和反射目标计划；本次映射可与前处理映射不同。固定凸球面支撑和 AA 写回目标须留在最细有效区内，体积力为零。短程结构与位级检查见[联合契约](../Benchmarks/RefinedSphere3D/README.md)，不等于球体物理验收。

V13 在稀疏层级上按块保存反射目标几何输运计划。前处理按源格及 D3Q19 方向合并源支撑的体积和一阶矩，并检查反射后每个目标格／方向的入射体积；独立 IBM 模块使用碰撞后的物理分布函数及局部梯度重构，在 GPU 上生成源列贡献、载荷和 AA 目标槽值。`T33_sparse_sphere.py` 生成 V13 包；T34／T35／T36 可读取 V13 包。小球开发包已经通过 0／1／2／10 粗步 × 1／2／4 rank 的整场逐位比较，详见[小球 AA 记录](../Benchmarks/RefinedSphere3D/v13_small_aa_bitwise_20261203.json)。修复层间虚拟缺口的半步时序后，D48 带载荷的 0／1／2／10 粗步 × 1／2／4 rank 整场逐位与质量账本通过；[`t*=150` 记录](../Benchmarks/RefinedSphere3D/v13_d48_reentry_fixed_t150_trial_20261204.json)的后期阻力和横向升力均接近参考，[近壁检查](../Benchmarks/RefinedSphere3D/v13_d48_reentry_fixed_t150_nearwall_20261204.json)通过。但是[外层界面 A／B 对照](../Benchmarks/RefinedSphere3D/v13_d48_outer_interface_ab_reentry_fixed_t150_20261204.json)中横向升力变化 +8.88%，超过 3% 敏感性门槛。D96 五层 L4 球壳已完成包、目标行及 0／1／2／10 步 × 1／2／4 rank 整场逐位检查，[`t*=1` 试算](../Benchmarks/RefinedSphere3D/v13_d96_l4_t1_trial_20261204.json)和[`t*=20` 试算](../Benchmarks/RefinedSphere3D/v13_d96_l4_t20_trial_20261204.json)已输出真实中心截面；后者的[近壁检查](../Benchmarks/RefinedSphere3D/v13_d96_l4_t20_nearwall_20261204.json)未发现迎风切格负切向速度，但后期载荷、网格和界面敏感性尚待验收，Re=250 物理验收未放行。V13 的公式与几何闭合条件见[方法契约](IBM/METHOD.md)。

V14 只扩展带反射输运的稀疏案例包，允许入口和出口采用不同的 L0 缓冲层宽度。`sphere.sponge_width_cells` 仍为两端共同默认值；`sphere.inlet_sponge_width_cells`、`sphere.outlet_sponge_width_cells` 可分别覆盖它。显式提供任一新键便写 V14，即使两个宽度相等；未提供新键的历史输入仍写 V13。V14 `Header` 在原宽度行写入入口、出口两个整数；读取旧 V13 时，单个宽度映射到两端。两端缓冲层仅作用于 L0，最细层 Surfel 及其反射输运支撑都须离各自缓冲层至少一格。V14 是出口宽度敏感性测试所需的输入契约，尚未通过物理验收。

每层常驻一份 AA 分布函数和一层 ghost；`FixedHierarchyDriver` 从各细层网格块粗化得到父层覆盖区域，不要求调用方重复提供；每个 L0 步推进第 ℓ 层 `2^ℓ` 步，完成后对未被下层覆盖的单元做体积加权复合诊断。复合动量和动能与单层诊断一样使用半步力修正后的物理速度；`lbm3d_composite_force_contract` 检查有力双层初态的复合口径。`CoarseFineBoundary` 只在界面壳暂存出射与入射方向，按八个细体积的逐方向物理分布函数拆分／合并；细层虚拟外壳只流移，碰撞仍仅在有效细格执行。分层生产入口支持复合标量诊断、终态复合宏观截面和 10＋50 粗步纯推进计时；启用 `lbm3d.timing=1` 时须满足上述纯单步计时配置。紧凑整场摘要仍只用于单层入口；验证构建的分层 FIFO 按需输出各层有效区 19 分量，供测试脚本在内存中比较，不保存整场文件。补丁自身不设通用格数下限：父层两格边距是算法条件；Surfel 路线另需满足最细层支撑留边。实际补丁厚度及关注区域到界面的距离须按局部特征尺度、界面误差和载荷收敛选择。四层 16³ 补丁未通过 TGV 密度精度门槛，历史二阶构建的 64³ 无力全周期 TGV 已与全细 512³ 参考对照；该精度结果不能外推到当前三阶构建、开边界或 Surfel 球体。

`lbm3d_preprocess` 根据案例输入，在所有 MPI rank 上用 `VisMF` 并行写出四分量 FP64 `InitialMacros`（顺序为密度、三维速度）；V4 `Header` 保存物理范围、网格块、网格分块参数、固定的 `dimensionless` 单位约定、边界、体积力及可选的块到 rank 推荐映射；所有数据和包头写完后，以同目录重命名发布 `Complete` 标记。求解器只从案例包取得网格与几何，不再要求包内 `inputs` 文件。`case.kind=uniform` 始终可用：`case.rho/ux/uy/uz` 指定密度与速度（默认 1、0、0、0），可选的 `case.force_x/y/z` 指定均匀体积力；`case.boundary_x/y/z` 逐轴选择 `periodic`（默认）或 `no_slip_wall`，并与 `geometry.is_periodic` 核对。求解器程序选择本次运行映射，读取各 rank 的宏观初态，从运行输入读取黏度，再将物理设置、显式网格配置与内存初态回调交给 `Driver`。例如：

```sh
mpiexec -n 2 build-preprocess-cpu/lbm3d_preprocess \
  Benchmarks/TGV3D/inputs_smoke_64 case.kind=tgv package.path=/shared/tgv-case
mpiexec -n 4 build/lbm3d/lbm3d \
  package.path=/shared/tgv-case physics.nu=0.06 max_step=100 amrex.the_arena_init_size=0
```

自定义前处理案例调用 `InitialMacroWriter::Fill` 时，逐格回调由本 rank 的多个 OpenMP 主机线程共享调用；回调应只读、线程安全、对同一格点返回确定结果，并声明 `noexcept`。接口在编译期检查只读调用和 `noexcept`，避免异常越过 OpenMP 并行区域。

Surfel 前处理可从输入文件分别读取 `surfel.clipping_fraction`、`surfel.area_fraction`、`surfel.grazing_fraction`、`surfel.fluid_zero_fraction` 和 `surfel.target_partition_fraction`；未设置时依次采用 `1e-12`、`1e-12`、`1e-12`、`1e-12`、`1e-10`。它们分别控制格宽尺度的几何裁剪、格面面积尺度的小面片剔除、近切向方向筛选、格体积尺度的近零流体分类，以及反射目标分配相对体积检查；输入须为有限正数，其中裁剪与近零流体比例小于 `0.5`，其余比例小于 `1`。前处理在日志中输出实际采用的值；改变参数须重新生成案例包。以 FP64 机器精度定义的舍入护栏和案例包完整性检查是固定数值契约，集中使用有名称的常量，不作为案例调参项。

TGV、方管案例脚本先调用前处理程序生成临时包，再调用同一个 `lbm3d`；脚本不运行 CMake。求解器的可选运行诊断为 `lbm3d.metrics_interval`（在线密度、动能与正性）、单层的 `lbm3d.field_summary=1`（最终 23 个紧凑字段摘要），以及 `lbm3d.sample_plane_path` 配合 `lbm3d.sample_plane_axis` 和单层的 `lbm3d.sample_plane_index` 或分层必需的物理坐标 `lbm3d.sample_plane_position`（最终宏观场截面）；截面位置会在推进前按案例几何校验。`lbm3d.sample_points_input/output` 可读取 CSV 中的物理坐标，按 65,536 点一批输出终态稀疏宏观量并保持输入顺序，分层时取最细有效层；输入与输出必须指向不同文件。验证构建启用 `-DLBM_ENABLE_TEST_HOOKS=ON` 后，另可使用 `lbm3d.timing=1`（第 11～60 步计时）和 `LBM_FIELD_FIFO`（向 FIFO 输出有效区 19 个存储分量，仅用于逐字节测试）。这些操作集中在应用层 `RunDiagnostics`，`Driver` 与数值核心不解析案例种类。生产构建默认关闭测试钩子。

需要两张末态截面时，第二张使用 `lbm3d.sample_plane2_path`、`lbm3d.sample_plane2_axis`，并指定单层的 `lbm3d.sample_plane2_index` 或分层的 `lbm3d.sample_plane2_position`；两张均从同一末态分布函数读取瞬时宏观量。小球案例的 `--export-center-plane` 同时输出球心 `x-z` 与 `x-y` 截面，后者可观察沿 `y` 方向的非轴对称流场。示例：`lbm3d.sample_plane2_path=center_z.vtk lbm3d.sample_plane2_axis=2 lbm3d.sample_plane2_position=96`。

启用稀疏采样时，根 rank 在初态读取前逐行检查 CSV 格式和坐标范围，不常驻一份预检点集；终态按实际网格层级定位并采样。

各 rank 只读取当前映射下属于自己的 `MultiFab` 网格块，不由根 rank 收集整场初始场。求解器只在设备上暂存一个网格块的四分量宏观量，将其转换成 AA 初始分布函数；本 rank 的输入 `MultiFab` 保存在主机内存，读取完成后释放。CPU 前处理默认省略推荐映射，由 CUDA 求解器按本次 rank 和设备重新分区。需要保存前处理布局作专项分析时可设 `package.save_mapping=1`；只有 rank 数及逐 rank 主机、GPU 配置签名完全匹配时求解器才采用它，CPU 前处理写出的签名不会与 CUDA 求解器匹配。设置 `package.mapping_detail=1` 时，根 rank 按 rank 顺序打印实际采用的块 ID、格点数和硬件签名；只为该诊断收集各 rank 的短硬件标识。损坏的映射在读取时直接报错；同一个案例包可在不同 rank 数下运行。`lbm3d` 不链接 TGV 或方管案例代码，运行机器上的所有 rank 都需要访问同一案例包目录。

案例包是初态输入，时间步从 0 开始；它不承担 Restart。V4 增加固定的无量纲标记，旧 V3 包须用当前前处理程序重新生成。运行时须通过 `max_step`、`stop_time` 或 `lbm3d.wall_time_limit_s` 设置停止条件；前处理不会把步数写入案例包。黏度由求解器运行输入确定，不保存在案例包中；网格块划分取自案例包，运行时只可改变块到 rank 的映射。`InitialMacros` 是案例输入文件，不是数值测试的全场诊断输出。

当前只支持初值启动：读取四分量宏观场，从第 0 步生成分布函数。规划中的精确 Restart 将读取 19 分量 FP32 偏差场并恢复 AA 步数和时间，不重新生成平衡态；相应的 `fMultiFab` 并行 I/O 尚未实现。存储语义与验收要求见[实施任务](../LBM3D实施任务.md#按需启动的-fp32-分布函数-io)。

`-DLBM_BUILD_BENCHMARK_CASES=OFF` 可在 CPU 前处理构建中只保留均匀场入口，不编入 TGV、方管和球体开发案例。CPU 安装包导出 `LBM3D::caseio` 和前处理公共头文件；CUDA 安装包导出 `LBM3D::solver`、`LBM3D::hierarchy` 和求解器读取案例包所需的 `LBM3D::caseio`。外部案例须分别使用与其 AMReX 后端相匹配的安装前缀。单层求解器案例的 CMake 配置例如：

```cmake
find_package(LBM3D 0.1 CONFIG REQUIRED)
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
```

该脚本检查 1／2／4 卡下三类组合（两轴周期、一轴周期、全壁面），每类推进 11 步，核对壁面链接逐位回弹、存储质量与物理读取器质量一致、质量守恒和第 1／2／10／11 步有效区 19 个存储分量的整场逐字节一致；还检查单轴周期配置不成对与几何周期性不匹配时明确退出。字段通过 FIFO 流式比较，不写全场文件。新边界条件仍需单独的物理流动验收。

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

`70` 是当前 V100 工作站的架构值，其他 GPU 须改用对应架构。在本工作站，CMake 使用 `/usr/bin/c++`，AMReX 的 `MPI::MPI_CXX` 依赖提供系统 Open MPI 头文件和链接选项；不要把 `CMAKE_CXX_COMPILER` 设为 `mpicxx` 后再让 NVCC 单独编译 CUDA 源文件。安装包求解器示例直接设置 `SolverParameters` 的黏度和最大步数，初始化静止宏观场并检查两个 AA 步的全局质量；稀疏缓冲示例直接给 `CaseDefinition` 传入单分量强度场，检查首个偶步只有指定格点的 AA 存储改变；前处理示例从初始宏观场写出并重新读取 V4 案例包。它们均独立于生产程序入口。

构建目录默认启用混合精度。AMReX 仍须为双精度；已有构建目录会保留 CMake 缓存值，运行前应检查 `LBM_DISTRIBUTION_FP32=ON`。GPU 工作站使用系统 `/usr/bin/mpicxx` 构建的三维 CUDA AMReX，并用同一套系统 Open MPI 链接 LBM3D；该 MPI 未启用 CUDA 支持。

前处理输入需要与案例边界配置相符的三轴 `geometry.is_periodic` 和三向等距网格。所有长度、时间、密度、速度、运动黏度和力密度均采用同一套无量纲标度；数值约定 `dt=dx`，格点传播速度为 1。求解器运行时必须显式给出无量纲 `physics.nu`，不存在空气物性默认值。方管案例另需 `duct.force_y`。求解器启动时另给 `max_step`、`stop_time` 或正值 `lbm3d.wall_time_limit_s` 至少一种停止条件。`max_step=0` 可只执行初始化；`stop_time` 在完成某一步且该步物理时间达到目标时停止。`lbm3d.wall_time_limit_s` 默认为 0，此时不执行壁钟规约；生产构建也可显式启用壁钟停止，启用后在第 1 步及以后每 4 步同步检查一次，最多多完成 3 步。`lbm3d.progress_interval` 仅控制问题无关的步数日志间隔，默认 100。

求解器检查网格间距、松弛时间、力密度，以及初始物理分布函数和密度的有限性与正性；状态读取接口须在 `InitData()` 后使用。运行结束时，求解器程序总会检查有效区分布函数及宏观量有限，且分布函数和密度均为正；在线标量诊断仍由 `lbm3d.metrics_interval` 按需开启。`Driver` 不计算全局质量。案例可按需在所有 MPI rank 共同调用 `LBM3D::TotalMass()`，返回本层所有有效格点的 `∑ρΔV`；固定层级的复合质量还须排除被细层覆盖的父格，由 `ComputeCompositeMoments()` 计算。TGV 初始场使用 `tgv.U0`。当前体积力限于恒定均匀力密度；x-low 均匀速度入口、x-high 固定密度出口可与 y/z 周期面或成对开放远场面组合，开边界物理精度尚未验收。入口校验的 `|u|<0.3` 是格子速度输入界限；项目目标 `Ma<0.3` 还需检查流场最大局部速度与 D3Q19 声速 `1/√3` 的比值。当前没有动态重网格、重启或求解结果全场输出。
