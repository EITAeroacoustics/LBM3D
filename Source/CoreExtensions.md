# 核心接口与步末观察

适用于从 `015cd60` 开始的核心架构 P0／P1。用一项只读需求检验扩展边界。对每个完整粗步，读取指定有效格点的物理速度，并核对已有探针。保留配置文件交付方式、V23 算例包、断点身份和生产探针格式。

## P0　从安装包确定依赖

完整开发安装提供下列头文件和静态库。两种后端分别安装到独立前缀。仅安装 `Runtime` 适用于运行算例。完整头文件清单由 [CMakeLists.txt](../CMakeLists.txt) 的 `lbm3d_caseio_headers` 及各后端 `install(FILES ...)` 维护。

| 安装后端和导出目标 | 关键公开头文件 | 直接依赖的项目库 |
| --- | --- | --- |
| 两端 `LBM3D::caseio` | `CasePackage.H`、`EbPackage.H`、`SpongePackage.H`、`SurfelPackage.H` 及对应模型和记录类型 | 无 |
| CPU `LBM3D::caseio_writer` | `PreprocessCase.H`、`InitialMacroWriter.H`、`CasePackageWriter.H` 等写入接口 | `caseio` |
| CUDA `LBM3D::solver` | `Driver.H`、`CaseDefinition.H`、`LBM3D.H`、`GridLayout.H`、`PhysicalPopulations.H`、`StepObserver.H` | 无 |
| CUDA `LBM3D::hierarchy` | `FixedHierarchyDriver.H`、`CompositeMetrics.H` | `solver` |
| CUDA `LBM3D::ibm` | `ReflectedTransportCorrection.H`、`CompositeFluidVolumeCorrection.H` | `solver` |

应用程序装配输入、案例包和所需库。`RunPlan`、`RunDiagnostics`、`ProbeSeries`、`Checkpoint`、输入解析器和 Halo 实现属于内部细节。外部模块从安装前缀获取头文件，不添加源码目录。开发者编译扩展，用户通过配置启用随程序交付的功能。

[模块检查](../Tools/check_module_boundaries.py)按目录检查源码依赖，分别核对 CPU 与 CUDA 的安装头闭包，并检查根 CMake 文件和 `cmake/*.cmake` 中生产目标的直接链接。包括私有依赖、显式别名和生成器表达式内的字面目标名。变量拼接、函数动态生成的边需要复核展开结果。用[反向链接负例](../Tests/Reviews/test_module_boundaries.py)验证规则，用[独立消费者](../Tests/PackageConsumer/CMakeLists.txt)实际编译和链接两个安装前缀，并检查错配 AMReX 后端会被拒绝。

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

1. 实现 [StepObserver](Application/StepObserver.H)。仅 `AfterStep` 必需。在启动时确认输入、层级、格点、文件冲突及可用组合。预检只校验，不能分配推进状态、执行采样或发布结果。
2. 从 `Levels` 取借用的只读层。每次回调重新调用 `MakePhysicalPopulationReader()`，由 `ReadMoments` 解释 AA 奇偶步及 FP32 偏差编码。`DistributionState()` 提供布局和存储访问。不要把存储分量当作物理方向。回调返回前完成设备读取，不跨步保存 reader 或设备指针。
3. 所有 rank 按相同顺序注册和调用，空 rank 也维护一致的通信标签顺序。[示例](../Tests/PackageConsumer/VelocityObserver.cpp)通过 AMReX 的有效块和 `DistributionMap` 定位一个点。所有者完成本地读取，若与输出 rank 不同，只发送三个 FP64 数值。多点诊断沿用分组批处理，避免逐点同步和聚集整场。
4. 在包外用现有驱动的初始化和步末回调连接观察者，参见[单层入口](../Tests/PackageConsumer/observer.cpp)。应用内部由 [RunDiagnostics](Application/RunDiagnostics.cpp) 拥有观察者，[RunPlan](Application/RunPlan.cpp) 按需装配。未开启观察且无其他步末任务时传空回调，不为观察者新增显存、MPI 消息或归约。
5. 生产迁移限于分组探针。一个 `ProbeObserver` 持有全部组，继续批量采集并刷新 `LBM3D_PROBES_V1` 索引。重启样本仅供验证，探针从下一到期步写出。其他诊断、通用配置注册、断点身份和写状态扩展另行演进。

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
