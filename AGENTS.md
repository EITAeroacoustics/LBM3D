# LBM3D 开发规则

本文件约束 LBM3D 自有代码与提交；AMReX 作为独立安装库使用。项目面向大学课题组，优先保证数值步骤、参数和数据流易读、可复现。

## 当前范围

- 只构建三维 CUDA/MPI。当前可运行物理案例为单层全周期 TGV 和流向周期方管；数值格式固定 D3Q19、二阶平衡态、BGK、原地 AA，目标 Ma<0.3。
- 运算使用 FP64。默认以 FP32 `fMultiFab` 存储 `g_q=f_q-w_q`（全局静止平衡态 ρ₀=1、u=0）。Re=1600 TGV 已通过公开 DNS 的常规标量精度检查；混合精度作为确定路线，不再例行校验其计算结果或精度误差，也不再与 FP64 存储对照。`-DLBM_DISTRIBUTION_FP32=OFF` 仅供历史复现或明确的专项调查。
- 常驻一份 19 分量分布函数和一层 ghost；碰撞在格点局部计算宏观量，诊断按需归约，不常驻整场密度或速度。AA 奇偶步的物理方向和 ghost 时间语义必须明确。
- 诊断读取物理 `f_q` 或格点宏观量时使用核心的 `PhysicalPopulationReader`；案例不自行解释 AA 存储分量或 FP32 偏差编码。`DistributionState()` 只提供归约容器，不代表物理方向。
- 前处理案例通过 `PreprocessCase` 和 `InitialMacroWriter` 生成四分量初态；独立求解器案例通过 `CaseDefinition` 和 `InitialStateWriter` 提供初始状态、逐面边界条件与可选的均匀体积力密度；核心负责平衡态生成、存储编码、Guo 力项、AA 推进、Halo、无滑移壁面和运行控制。有力时宏观速度按半步冲量修正。支持周期面与静止无滑移壁面组合；每个轴上的周期面必须成对，且与 AMReX `geometry.is_periodic` 输入一致。
- 默认构建只有 `lbm3d_preprocess` 与 `lbm3d` 两个生产程序。均匀场前处理入口始终可用；TGV 和方管开发案例可选择编入前处理程序。Benchmark 脚本调用这两个程序，不构建专用案例入口。案例物理判据在脚本中应用；求解器运行适配层提供按需指标、紧凑摘要与截面采样。固定步窗计时和测试 FIFO 字节流只在 `LBM_ENABLE_TEST_HOOKS=ON` 的验证构建中启用，生产构建默认关闭。
- V4 案例包的 `Header` 是网格、几何与单位约定的唯一运行来源，统一采用 `dimensionless`；案例包写入接口先检查整场初态，所有文件写完后才写 `Complete`。`CaseIO` 解释包内几何和推荐映射，求解器入口分布式读取初态，再将显式 `Geometry`、`AmrInfo` 和内存初态交给核心。求解器运行时必须显式传入无量纲 `physics.nu`；停止条件和诊断来自运行输入。
- `Driver` 仅负责问题无关的初始化、推进、停止条件和步数进度；不强制全局质量归约。质量及其容差由需要该诊断的案例或测试决定。
- 同层通信使用 `HaloExchange`，只交换所需方向的存储值；物理壁面由 `WallBoundary` 在 Halo 完成后按 AA 奇偶步处理。当前没有 Pull、双缓冲、其他非周期边界、IBM、非均匀或随时间变化的体积源、局部加密或 VLES；不引入 CSoA 或旧输入兼容分支。
- 默认 `max_grid_size=64`、`blocking_factor=8`。最大容量测试设 `amrex.the_arena_init_size=0`，网格块调整须单独标记，不改写默认配置。
- MPI 交换固定使用主机暂存，不保留 GPU-aware MPI 运行时分支。GPU 工作站使用系统 Open MPI（未开启 CUDA 支持）构建 AMReX 与 LBM3D；默认网格和扩展测试均以这套依赖为口径。
- 普通案例的网格块到 MPI rank 分配交由 AMReX；并行案例包可提供推荐映射，仅在 rank 数、主机和 GPU 配置匹配时采用，否则重新分区。求解器的通信依赖与重叠调度依据实际分区生成，不按测试工作站拓扑固定分区方向。
- 保持现有 `HaloExchange` 的 `Begin/Finish` 通信调度。多种提前拷贝、提前解包和分批发送方案未显示稳定收益；后续不再以改进通信重叠调度为目标开展实现或性能试验。通信正确性修复仍按数值与多卡门槛验证。
- TGV3D 保留单卡容量测试，不再运行强弱扩展。强弱扩展统一由 SquareDuctScaling 测试：强扩展固定 `N × 4N × N` 总格点，弱扩展每卡 `N³` 格点，1／2／4 卡沿 y 分区；默认 `N=128`，强扩展可测 128／256，弱扩展可测 128／256／512。以 10 步预热后的 50 步纯推进计时，1／2／4 卡各交错重复三次；单卡仅作效率基线，报告 2／4 卡的时间和效率，不做分段计时。默认 `max_grid_size=64`，容量档单独设 `amrex.the_arena_init_size=0`。

## 实现与文档

- 延续 AMReX 风格，模块职责和依赖方向清楚；仅为真实重复或明确边界增加抽象。检查集中在输入、资源和关键数值不变量，错误信息要指出原因。
- C++ 类型、函数和枚举项用 `PascalCase`，局部变量、参数及 `constexpr` 常量用 `snake_case`，成员变量用 `m_` 前缀；宏用大写下划线。Python 函数与变量用 `snake_case`，常量用大写下划线。`i/j/k/q` 和 `rho/nu/tau/dt` 可作局部索引或标准物理符号；其余名称须说明物理量、方向或计数含义，避免 `user_2` 一类占位名。旧代码在相关修改时逐步统一。
- `.editorconfig` 统一文本格式，`.clang-format` 规范 C++，`ruff.toml` 规范 Python。版本固定在 `Tools/style-requirements.txt`；提交钩子与 PR 检查格式化改动行，并检查被改 Python 文件的基础 lint。PR 同时运行不依赖 GPU 的 Python 单元测试；CUDA/MPI 门槛在工作站执行。数值语义与命名含义仍由代码审查负责。配置和用法见 [风格检查](Tools/check_style.py)。
- 不修改上游 AMReX；P1 冻结对照 [reference_p1_fp64.json](Benchmarks/TGV3D/reference_p1_fp64.json) 保持原样。常规数值测试只写标量、探针、紧凑摘要、计时和日志；案例包 I/O 测试可在临时目录写入四分量初始场，完成后删除。未来精确续算的专项验收可在临时目录写 checkpoint，具体门槛见[实施任务](LBM3D实施任务.md#按需启动的-fp32-分布函数-io)。
- 文档各司其职：根 [README](README.md) 说明当前能力；[Source/README](Source/README.md) 说明架构与构建；[TGV/README](Benchmarks/TGV3D/README.md) 和[方管/README](Benchmarks/SquareDuct/README.md) 说明物理案例；[SquareDuctScaling](Benchmarks/SquareDuctScaling/README.md) 只记录强弱扩展测试；[TESTS](Benchmarks/TGV3D/TESTS.md) 是测试判据与结果入口；[项目目标](项目目标.md) 和 [实施任务](LBM3D实施任务.md) 只保留路线与待办。具体容量数值以 [测试数据](Benchmarks/TGV3D/capacity_limits_20261130.json) 为准，避免多处复制。

## 提交前代码审查

每次提交先审查完整 diff，按以下顺序记录发现并修复：

1. **范围与接口**：核对需求、模块边界、命名、未使用文件和输入选项；不混入无关重构或旧路线。
2. **数值与数据流**：追踪初始化、AA 奇偶步、碰撞和诊断；检查 D3Q19 方向、质量、正性、FP64 运算及 FP32 只在偏差存储边界量化。
3. **并行与资源**：检查 halo 分量和跨面方向、MPI 收发计数与同步、GPU 指针生命周期、ghost 容量及峰值显存；扩展性能只用 10 步预热后的 50 步纯推进计时。
4. **验证与交付**：按改动范围做针对性检查。运行控制修改用 `T10_lifecycle_contract.py`；初始化、AA、通信或分布函数诊断修改用 `T08_gpu_smoke.py` 检查短程运行与多卡功能；壁面修改用 `T13_wall_boundary.py` 检查 AA 奇偶回弹、质量和 1／2／4 卡字段指纹；体积力修改用 `T14_square_duct.py` 检查解析剖面收敛和 1／2／4 卡一致性；案例包 I/O 修改用 `T15_case_package.py` 检查跨 rank 分布式读取、映射选择、整场逐字节一致性、无量纲黏度缺失、非法单位、初态无效和缺少完成标记；MPI 写入修改可用 `T11_mpi_bitwise.py` 核对跨卡一致性。这些检查验证代码行为，不重做混合精度的物理误差验收。`T07_dns_re1600.py`、`T09_128_bitwise.py` 保留作历史复现或明确要求的专项调查，不作为例行门槛；P1 原始矩阵从历史提交复现。新物理问题或新边界条件另做专项验收。仅文档、脚本格式改动不要求 GPU 重跑。核对结果、文档和无全场输出；暂存后运行风格检查，并复查 `git diff --cached` 与 `git diff --cached --check`。

数值错误、竞态、越界、目标工况内存不足、验收失败或无法解释的结果会阻断提交；容量搜索中预期的下一档 OOM 须明确记录。未运行的检查标为未运行。审查结论说明改动、证据和剩余限制，不把容量通过写成精度通过。
