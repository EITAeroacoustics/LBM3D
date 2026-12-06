# LBM3D 开发规则

本文件是 LBM3D 自有代码与提交的现行规则；AMReX 作为独立安装库使用。项目面向大学课题组，优先保证数值步骤、参数和数据流易读、可复现。历史验收和后续需求分别以测试记录及实施任务为准。

## 当前范围

- 求解器只构建三维 CUDA/MPI；前处理只构建三维 MPI/OpenMP CPU。两者使用独立的 AMReX 安装和构建目录。已验收物理案例为单层全周期 TGV、流向周期方管，以及限定分辨率的固定四层全周期 TGV；四层最细 Surfel 已通过短程结构数值门槛，球体 Re=250／100／300 的物理验收仍未完成；数值格式固定 D3Q19、二阶平衡态、BGK、原地 AA，目标 Ma<0.3。
- 运算使用 FP64。默认以 FP32 `fMultiFab` 存储 `g_q=f_q-w_q`（全局静止平衡态 ρ₀=1、u=0）。Re=1600 TGV 已通过公开 DNS 的常规标量精度检查；混合精度作为确定路线，不再例行校验其计算结果或精度误差，也不再与 FP64 存储对照。`-DLBM_DISTRIBUTION_FP32=OFF` 仅供历史复现或明确的专项调查。
- 单层常驻一份 19 分量分布函数和一层 ghost；固定加密时每层各有一份，界面暂存仅占界面面积级内存。碰撞在格点局部计算宏观量，诊断按需归约，不常驻整场密度或速度。AA 奇偶步的物理方向和 ghost 时间语义必须明确。
- 诊断读取物理 `f_q` 或格点宏观量时使用核心的 `PhysicalPopulationReader`；案例不自行解释 AA 存储分量或 FP32 偏差编码。`DistributionState()` 只提供归约容器，不代表物理方向。
- 前处理案例通过 `PreprocessCase` 和 `InitialMacroWriter` 生成四分量初态；独立求解器案例通过 `CaseDefinition` 和 `InitialStateWriter` 提供初始状态、逐面边界条件与可选的均匀体积力密度。核心负责平衡态生成、存储编码、Guo 力项、AA 单步推进、Halo 和域外边界；`Driver` 负责运行控制。有力时宏观速度按半步冲量修正。支持周期面与静止无滑移壁面组合；x-low 远场速度特征入口、x-high 固定密度出口且 y/z 周期是尚未物理验收的开发路径。每个轴上的周期面必须成对，且与 AMReX `geometry.is_periodic` 输入一致。
- 两个生产程序分别构建：`LBM_PREPROCESS_ONLY=ON` 的 CPU 构建生成 `lbm3d_preprocess`，默认 CUDA 构建生成 `lbm3d`。前处理不保留 GPU 实现。均匀场前处理入口始终可用；TGV、方管和球体开发案例可选择编入前处理程序。普通案例脚本调用这两个程序；局部加密验证另显式构建测试目标，不构建专用生产案例入口。案例物理判据在脚本中应用；求解器运行适配层提供按需指标、紧凑摘要与截面采样。固定步窗计时和测试 FIFO 字节流只在 `LBM_ENABLE_TEST_HOOKS=ON` 的验证构建中启用，生产构建默认关闭。
- V4 案例包的 `Header` 是网格、几何与单位约定的唯一运行来源，统一采用 `dimensionless`；V6 增加按块保存的 Surfel 静态记录，V7 增加入口速度、出口密度及是否包含 Surfel 的标志；V8 增加开边界缓冲层的显式宽度；V10 保存固定 2:1 嵌套层级和逐层四分量宏观初态；V11 在最细层保存 Surfel 记录和所属层编号；V12 支持稀疏矩形块层级，并按层保存有效区的稀疏流体体积与质心记录；V13 按块保存固定凸体的反射目标输运计划。V6/V7/V8 的 Surfel 是单层开发路径，V11/V12/V13 为固定多层开发路径，均未完成球体物理验收。案例包写入接口检查初态，分层包逐层生成、写入并释放暂存场；所有文件写完后才写 `Complete`。`CaseIO` 解释包内几何和推荐映射，求解器入口分布式读取初态，再将显式 `Geometry`、`AmrInfo` 和内存初态交给核心；Surfel 求解经过独立模块和问题无关的单步修正接口。求解器运行时必须显式传入无量纲 `physics.nu`；停止条件和诊断来自运行输入。
- `Driver` 和 `RefinedDriver` 仅负责问题无关的初始化、推进、停止条件和步数进度；多层递归每个父步包含两个子步。不强制全局质量归约；质量及其容差由需要该诊断的案例或测试决定。
- 同层通信使用 `HaloExchange`，只交换所需方向的存储值；固定层间界面使用 `CoarseFineBoundary` 做逐方向守恒体积拆分／合并。域外静止壁面由 `WallBoundary`、x 向特征入口／固定密度出口由 `OpenBoundary` 在 Halo 完成后按 AA 奇偶步处理。V11/V12/V13 仅在最细层执行 Surfel 修正；x-open/y,z 周期组合的 sponge 宽度按 L0 格数记录，细层不重复应用，首个细层 patch 与 L0 sponge 至少隔一粗格。当前没有 Pull、双缓冲、非均匀或随时间变化的体积源、动态重网格或 VLES；Surfel IBM、入口／出口以及 Surfel 与加密联合计算均未通过球体物理验收；不引入 CSoA 或旧输入兼容分支。
- TGV 容量与 SquareDuctScaling 脚本默认 `max_grid_size=64`、`blocking_factor=8`；其他案例按各自输入设置。网格设置由前处理写入案例包。最大容量测试设 `amrex.the_arena_init_size=0`，修改分块参数时在测试记录中注明。
- MPI 交换固定使用主机暂存，不保留 GPU-aware MPI 运行时分支。GPU 工作站使用系统 Open MPI（未开启 CUDA 支持）构建 AMReX 与 LBM3D；默认网格和扩展测试均以这套依赖为口径。
- 当前不支持 AMReX MPI team 共享 FAB 配置；`HaloExchange` 只维护已验收的普通 MPI rank 路径，构建时遇到 `BL_USE_TEAM` 明确报错。
- 普通案例的网格块到 MPI rank 分配交由 AMReX；并行案例包可提供推荐映射，仅在 rank 数、主机和 GPU 配置匹配时采用，否则重新分区。求解器的通信依赖与重叠调度依据实际分区生成，不按测试工作站拓扑固定分区方向。
- 保持现有 `HaloExchange` 的 `Begin/Finish` 通信调度；当前不再开展通信重叠调度优化试验。通信正确性修复仍按数值与多卡门槛验证。
- TGV3D 用于数值回归和单卡容量测试；强弱扩展由 SquareDuctScaling 测试，采用 1／2／4 卡、10 步预热后的 50 步纯推进计时，只报告 2／4 卡效率。具体网格、分区和重复次数以 [SquareDuctScaling 测试说明](Benchmarks/SquareDuctScaling/README.md)为准。

## 实现与文档

- 延续 AMReX 风格，模块职责和依赖方向清楚；仅为真实重复或明确边界增加抽象。检查集中在输入、资源和关键数值不变量，错误信息要指出原因。
- C++ 类型、函数和枚举项用 `PascalCase`，局部变量、参数及 `constexpr` 常量用 `snake_case`，成员变量用 `m_` 前缀；宏用大写下划线。Python 函数与变量用 `snake_case`，常量用大写下划线。`i/j/k/q` 和 `rho/nu/tau/dt` 可作局部索引或标准物理符号；其余名称须说明物理量、方向或计数含义，避免 `user_2` 一类占位名。旧代码在相关修改时逐步统一。
- `.editorconfig` 统一文本格式，`.clang-format` 规范 C++，`ruff.toml` 规范 Python。版本固定在 `Tools/style-requirements.txt`；提交钩子与 PR 检查格式化改动行，并检查被改 Python 文件的基础 lint。PR 同时运行不依赖 GPU 的 Python 单元测试；CUDA/MPI 门槛在工作站执行。数值语义与命名含义仍由代码审查负责。配置和用法见 [风格检查](Tools/check_style.py)。
- 不修改上游 AMReX；P1 冻结对照 [reference_p1_fp64.json](Benchmarks/TGV3D/reference_p1_fp64.json) 保持原样。常规数值测试只写标量、探针、紧凑摘要、计时和日志；案例包 I/O 测试可在临时目录写入四分量初态及静态 Surfel 记录，完成后删除。当前能力、测试判据和后续任务分别见 [求解器说明](Source/README.md)、[测试说明](Benchmarks/TGV3D/TESTS.md)和[实施任务](LBM3D实施任务.md)。

## 提交前代码审查

每次提交先审查完整 diff，按以下顺序记录发现并修复：

1. **范围与接口**：核对需求、模块边界、命名、未使用文件和输入选项；不混入无关重构或旧路线。
2. **数值与数据流**：追踪初始化、AA 奇偶步、碰撞和诊断；检查 D3Q19 方向、质量、正性、FP64 运算及 FP32 只在偏差存储边界量化。
3. **并行与资源**：检查 halo 分量和跨面方向、MPI 收发计数与同步、GPU 指针生命周期、ghost 容量及峰值显存；扩展性能只用 10 步预热后的 50 步纯推进计时。
4. **验证与交付**：按改动范围做针对性检查。运行控制修改用 `T10_lifecycle_contract.py`；末态有效性检查用 `T17_final_state.py`；初始化、AA、通信或分布函数诊断修改用 `T08_gpu_smoke.py` 检查短程运行与多卡功能；壁面修改用 `T13_wall_boundary.py` 检查 AA 奇偶回弹、质量和 1／2／4 卡有效区 19 分量逐字节一致；体积力修改用 `T14_square_duct.py` 检查解析剖面收敛和 1／2／4 卡一致性；V4 案例包 I/O 修改用 `T15_case_package.py` 检查跨 rank 分布式读取、映射选择、整场逐字节一致性与输入失败；Surfel V6 包修改另用 `T20_surfel_package.py` 覆盖 1／2／4 rank 写入和重映射读取；Surfel 单步路径使用 `T23_surfel_aa_bits.py` 检查 0／1／2／10 步整场逐字节一致和体积加权质量；MPI 写入修改可用 `T11_mpi_bitwise.py` 核对跨卡一致性。这些检查验证代码行为，不重做混合精度的物理误差验收。`T07_dns_re1600.py`、`T09_128_bitwise.py` 保留作历史复现或明确要求的专项调查，不作为例行门槛；P1 原始矩阵从历史提交复现。新物理问题或新边界条件另做专项验收。仅文档、脚本格式改动不要求 GPU 重跑。核对结果、文档和无全场输出；暂存后运行风格检查，并复查 `git diff --cached` 与 `git diff --cached --check`。

   x 向入口／出口或 V7/V8 案例包修改另用 `T24_open_boundary.py` 检查均匀流解析场、球体边界宏观量以及 1／2／4 卡整场逐字节一致；该门槛不代替球体 Re 验收。

   V10 案例包、层间路由或 `RefinedDriver` 修改另用 `T27_fixed_refinement.py` 检查两层、`T28_four_level.py --structural-only` 检查四层 0／1／2／10／100 步的 1／2／4 卡逐字节一致和守恒，`T28_four_level.py --thin-only` 检查极薄补丁的结构正确性，`T30_four_level_physics.py` 对全细参考检查四层 64³ 的密度／速度、正性和复合守恒；`T29_four_level_resolution.py` 记录 16³→32³ 收敛趋势，T29/T30 相对比较使用同一构建的二进制。V11 最细层 Surfel、开边界或相关路由修改另用 `T31_refined_sphere_bits.py` 检查 0／1／2／10 粗步、1／2／4 rank 的全层 19 分量逐字节一致、复合质量、累计载荷和 V10 零 Surfel 回归，并重跑受影响的 T23／T24。T28 完整模式另记录每级面／棱／角的全细对照；16³ 四层 TGV 的密度物理门槛失败须保留在记录中，不把结构与位级通过写成该分辨率的物理精度通过。相邻层固定 2:1，每级子区距父边界至少两父格；V11 Surfel 支撑另需留在最细有效区内。不设统一最小层厚度，物理 patch 宽度按界面位置和载荷收敛确定。

   V12 稀疏层级或 Surfel 流体记录修改另用 `T33_sparse_sphere.py` 检查分布式案例包、映射与固体体积，用 `T34_sparse_sphere_bits.py` 检查 0／1／2／10 粗步 × 1／2／4 rank 的整场 19 分量逐位一致。改动稀疏层间半步／整步时序时，另用 `T31_sparse_diagonal_gap.py` 检查一格虚拟缺口的对角方向到达时间、复合质量和 1／2／4 rank 全场逐位一致。`T35_re250_sparse.py` 与 `T36_near_wall.py` 分别记录载荷和近壁速度，属于 Re=250 物理诊断，短程结果不等于物理验收。

   V13 反射输运修改另检查源格与目标格的体积、一阶矩闭合、碰撞后分布函数采样、GPU 反射目标归并及 AA 奇偶步唯一写入者；使用 V13 案例包重复 T33／T34 的分布式与整场逐位门槛。前处理流体格路由修改另运行 `T58_fluid_routing.py`，核对 1／2／4 rank 的静态记录。Re=250 长程载荷、近壁速度和网格／边界敏感性仍须按[球体物理验收协议](Benchmarks/RefinedSphere3D/ACCEPTANCE.md)独立判定，不能由小球或短程位级测试替代。

   前处理双后端、案例包硬件签名或共享反射矩公式修改，另构建 MPI/OpenMP 前处理，运行 CPU 生成包的 T33／T34，并用 T57 对照同版本 CPU／CUDA 包。性能结论采用同输入、同 rank 与分块、相反运行顺序的完整前处理计时，同时记录逐 rank 主机峰值内存；GPU 内存与共享文件系统表现按目标机器另测。

数值错误、竞态、越界、目标工况内存不足、验收失败或无法解释的结果会阻断提交；容量搜索中预期的下一档 OOM 须明确记录。未运行的检查标为未运行。审查结论说明改动、证据和剩余限制，不把容量通过写成精度通过。
