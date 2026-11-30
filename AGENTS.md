# LBM3D 开发规则

本文件约束 LBM3D 自有代码与提交；AMReX 作为独立安装库使用。项目面向大学课题组，优先保证数值步骤、参数和数据流易读、可复现。

## 当前范围

- 只构建三维 CUDA/MPI。当前可运行物理案例为单层全周期 TGV；数值格式固定 D3Q19、二阶平衡态、BGK、原地 AA，目标 Ma<0.3。
- 运算使用 FP64。默认以 FP32 `fMultiFab` 存储 `g_q=f_q-w_q`（全局静止平衡态 ρ₀=1、u=0）。Re=1600 TGV 已通过公开 DNS 的常规标量精度检查；例行验证只使用混合精度，不再进行 FP64 与混合精度的双路线对比。`-DLBM_DISTRIBUTION_FP32=OFF` 仅供历史复现或明确的专项调查。
- 常驻一份 19 分量分布函数和一层 ghost；碰撞在格点局部计算宏观量，诊断按需归约，不常驻整场密度或速度。AA 奇偶步的物理方向和 ghost 时间语义必须明确。
- 诊断读取物理 `f_q` 或格点宏观量时使用核心的 `PhysicalPopulationReader`；案例不自行解释 AA 存储分量或 FP32 偏差编码。`DistributionState()` 只提供归约容器，不代表物理方向。
- 案例通过 `Problem` 提供初始宏观场函数与边界条件选择；核心负责平衡态生成、存储编码、AA 推进、Halo 和运行控制。当前边界选择仅有全周期，须与 AMReX `geometry.is_periodic` 输入一致；不为尚未实现的边界类型建立空分支。
- 同层通信使用 `HaloExchange`，只交换所需方向的存储值。当前没有 Pull、双缓冲、非周期边界、IBM、体积源、局部加密或 VLES；不引入 CSoA 或旧输入兼容分支。
- 默认 `max_grid_size=64`、`blocking_factor=8`。最大容量测试设 `amrex.the_arena_init_size=0`，网格块调整须单独标记，不改写默认配置。

## 实现与文档

- 延续 AMReX 风格，模块职责和依赖方向清楚；仅为真实重复或明确边界增加抽象。检查集中在输入、资源和关键数值不变量，错误信息要指出原因。
- C++ 类型、函数和枚举项用 `PascalCase`，局部变量、参数及 `constexpr` 常量用 `snake_case`，成员变量用 `m_` 前缀；宏用大写下划线。Python 函数与变量用 `snake_case`，常量用大写下划线。`i/j/k/q` 和 `rho/nu/tau/dt` 可作局部索引或标准物理符号；其余名称须说明物理量、方向或计数含义，避免 `user_2` 一类占位名。旧代码在相关修改时逐步统一。
- `.editorconfig` 统一文本格式，`.clang-format` 规范 C++，`ruff.toml` 规范 Python。版本固定在 `Tools/style-requirements.txt`；提交钩子与 PR 检查格式化改动行，并检查被改 Python 文件的基础 lint。数值语义与命名含义仍由代码审查负责。配置和用法见 [风格检查](Tools/check_style.py)。
- 不修改上游 AMReX；P1 冻结对照 [reference_p1_fp64.json](Benchmarks/TGV3D/reference_p1_fp64.json) 保持原样。新测试只写标量、探针、紧凑摘要、计时和日志，不写全场或 checkpoint。
- 文档各司其职：根 [README](README.md) 说明当前能力；[Source/README](Source/README.md) 说明架构与构建；[TGV/README](Benchmarks/TGV3D/README.md) 说明案例；[TESTS](Benchmarks/TGV3D/TESTS.md) 是测试判据与结果入口；[项目目标](项目目标.md) 和 [实施任务](LBM3D实施任务.md) 只保留路线与待办。具体容量数值以 [测试数据](Benchmarks/TGV3D/capacity_limits_20261130.json) 为准，避免多处复制。

## 提交前代码审查

每次提交先审查完整 diff，按以下顺序记录发现并修复：

1. **范围与接口**：核对需求、模块边界、命名、未使用文件和输入选项；不混入无关重构或旧路线。
2. **数值与数据流**：追踪初始化、AA 奇偶步、碰撞和诊断；检查 D3Q19 方向、质量、正性、FP64 运算及 FP32 只在偏差存储边界量化。
3. **并行与资源**：检查 halo 分量和跨面方向、MPI 收发计数与同步、GPU 指针生命周期、ghost 容量及峰值显存；性能结论只用纯推进计时。
4. **验证与交付**：按改动风险在 GPU 工作站执行两级门槛：涉及初始化、AA、通信或分布函数诊断的改动先运行 `T08_gpu_smoke.py`，检查 0/10/11 步和 1/2/4 卡；初始化映射、数值核心、存储或通信改动及阶段验收再运行 `T07_dns_re1600.py` 的 128³/256³/512³ 公开 DNS 回归。仅文档、脚本格式改动不要求 GPU 重跑。核对结果、文档和无全场输出；暂存后运行风格检查，并复查 `git diff --cached` 与 `git diff --cached --check`。

数值错误、竞态、越界、目标工况内存不足、验收失败或无法解释的结果会阻断提交；容量搜索中预期的下一档 OOM 须明确记录。未运行的检查标为未运行。审查结论说明改动、证据和剩余限制，不把容量通过写成精度通过。
