# RefinedSphere3D：固定分层球体案例

当前固定边界使用 V25 案例包。前处理生成稀疏矩形块 2:1 层级、逐层初始宏观场与流体体积／质心、最细层 EB2 边界和 D3Q19 反射计划。y/z 侧面和稀疏缓冲由包内设置决定。求解器以本次 `DistributionMapping` 分布式读取并执行 AA 推进。

| 适用版本 | 使用范围 |
|---|---|
| V25 | 新算例须重建旧包。按[项目限制](../../Docs/LBM-project-constraints.md#测试范围与资源限制)只测试 D96 及以下，优先小球或 D48。见[GPU 验证](../../Tests/IBM/eb_gpu_20261212.md) |
| V18 | [Re=250 验收协议](ACCEPTANCE.md)保留原判据和适用条件。短程逐位一致不能证明长程物理结果通过 |
| V13／V15／V17 | [Re=100／300 协议](RE100_RE300_ACCEPTANCE.md)采用 V13 布局，其他旧包结果按各自版本查阅。文中的 D144、D192 及 [EB10–13 试验](../../Tests/IBM/eb_delivery_20261212.md)仅供追溯，不得据此新建或运行超限算例 |

**Re=250 稳定性复核（2026-12-12）**　[原 D48 无缓冲试算](eb2_re250_d48_20261212/loads.png)在五项自动检查通过时仍出现载荷振荡放大。长程诊断改用 x 入口、出口各 12 格 L0 Type II 缓冲，保留 y/z 周期和初始扰动，每个粗步记录载荷。D48 和 D96 在 t*=100–200 的四个连续窗口内，阻力和横向升力标准差均逐段下降。见 [D48 与 D96 的结果和复现命令](eb2_re250_stability_20261212/README.md)。三档网格、球面、界面和外边界敏感性尚待验收，Re=100／300 物理验收暂停。

[D96 六面缓冲与长方体加密试算](eb2_d96_box_sixface_20261212/README.md)采用独立生成器，保留上述周期侧面基准。球壁每直径 96 格，尾流按 48、24、12 格分段加密至球心下游 12D。

## 三案例回归中的小球

[混合边界模板](../../Examples/RefinedSphere3D/preprocess.inputs)采用 x 速度入口和密度出口、y 理想自由滑移和对称、z 远场，六个面各两格缓冲。数值回归用 `T61_side_far_field_sphere.py --mixed-sponge`，安装版用 `Tests/Core/installed_cases.py` 交叉验证逐面配置与原生参数。见[验证记录](../../Tests/Reviews/boundary_matrix_20261213.md)。本目录的 Re 和网格敏感性专项保留各自的物理输入。

## 测试职责

| 脚本 | 检查内容 |
| --- | --- |
| `T33_sparse_sphere.py` | 生成 V25 包、分布式读写、静态几何与短程运行；可选末态球心 `x-z`／`x-y` 截面 XDMF |
| `T34_sparse_sphere_bits.py` | 0／1／2／10 粗步 × 1／2／4 rank 的全部有效区 19 分量逐位一致；y/z 周期且无缓冲时核对质量和动量账本，其他边界组合可比较载荷 |
| `T35_re250_sparse.py` | 读取完成包做指定 Re、步数和载荷窗口的物理试算；可输出真实粗细网格的末态球心 `x-z`／`x-y` 截面 |
| `T36_near_wall.py` | 从完成包准备切割格采样点，再分析近壁速度符号与体积加权统计 |
| `T38_l4_surface_shell.py`、`T39_l4_package_support.py` | 生成和核对 D96 五层壳网格，显式写入两端各 12 格的固定案例配置 |
| `T40_re250_fixed_gates.py` | 按冻结的 Re=250 阈值审查长程结果，`--check-loads` 另查逐步波动，支持 CSV 或 gzip |
| `T44_compact_support_shell.py` | 从已完成的五层 D96 包提取紧凑壳网格，L5 分支仅供历史追溯 |
| `T56_rectangular_sphere_grid.py` | 默认四层 D96 矩形网格，`--outer-level` 对应历史 D192 |
| `T58_fluid_routing.py` | 检查静态流体记录跨 rank 路由 |
| [`T67_surfel_centroid_density.py`](../../Tests/IBM/T67_surfel_centroid_density.py) | 检查 EB2 多边形闭合与朝向、顶点、均匀与非均匀终态密度、每面元一份质心密度，以及 1／2／4 rank 的 `.xdmf` 输出逐值一致 |

Re=250 双端缓冲 D48 示例。若要复查无缓冲的质量、动量账本，省略 `--x-sponge-cells 12 12`，在新目录写包。

```sh
python3 Benchmarks/RefinedSphere3D/T33_sparse_sphere.py \
  /path/to/lbm3d_preprocess_contract /path/to/lbm3d_solver_contract /shared/output/sphere-v25 \
  --x-sponge-cells 12 12 --ranks 4 --gpu-devices 0,1,2,3 \
  --package-contract /path/to/lbm3d_refinement_package_contract \
  --transport-package-contract /path/to/lbm3d_reflected_transport_distributed_contract
```

已有相同球心、半径和细分数的二进制 STL 时，可加 `--stl-file /path/to/sphere.stl` 直接复用，避免重复生成几何文件；D48 五次细分的 T33 还要求与冻结网格 SHA256 一致，并核对文件顶点对应的固体体积。

`T51_reynolds_case.py` 只接受源清单哈希匹配的二进制 STL，派生 Re=100／300 输入时复制到新案例目录。旧 ASCII 案例包不能直接复用作新的物理对照，须重新前处理。

[D96 V17 六面缓冲 Re=300 二进制 STL 长程重算](v17_re300_d96_binary_stl_long_20261212.md)沿用最近一次 12000 粗步、`t*=80–100` 采样窗口和四卡配置；新几何经重新前处理，结果及[周期诊断](v17_re300_d96_binary_stl_periodic_20261212.json)均已保存。该试算只有两个完整升力周期，尚不满足周期诊断的五周期要求，也不构成 Re=300 物理验收。

[同一案例的 `t*=250` 重算](v17_re300_d96_binary_stl_t250_20261212.md)从初态运行 30000 粗步，在预定的 `t*=130–250` 窗口检出 15 个完整且稳定的升力周期；两个末态中心截面和含顶点密度的 Surfel `.pvtp`／`.vtp` 已取回并用 ParaView 读取。时长依据与仍未完成的物理验收范围见该记录和[验收协议](ACCEPTANCE.md)。

T34 使用 T33 输出的 `inputs`、已完成包和输入二进制 STL，从逐层有效 EB2 记录积分流体体积，另以 FP32 顶点独立记录 STL 体积；测试时须保留 STL，求解器运行本身不需要它。测试目标 `lbm3d_refined_surfel_contract` 需在验证构建中显式编译。T35 的 `trial_complete` 只表示计算完成，物理放行必须按[验收协议](ACCEPTANCE.md)逐项检查。Re=250 优先；通过后再测试 Re=100 和 Re=300。D48 基准的后期载荷与近壁单项检查已有记录，但外层界面敏感性未通过；D96 的载荷、网格、球面、边界敏感性仍待验收。短程逐位一致不能代替这些物理门槛。

[分布式 STL 的 D48 T33 记录](v13_distributed_stl_t33_r2_20261211.json)完成两 rank 前处理和两粗步求解，是旧 ASCII STL 几何的历史验收；[对应 T34 记录](v13_distributed_stl_t34_ranks_20261211.json)覆盖 0／1／2／10 粗步 × 1／2／4 rank，各步整场及逐层哈希一致。当前 T33/T34 使用二进制 STL 文件中实际保存的 FP32 顶点计算独立体积参考，并核对默认 D48 网格的固定 SHA256；旧记录不能作为新二进制几何的逐位基准。此前四 rank 使用 GPU `0,1,2,2`，即两 rank 共用一张卡。此 D48 布局的 `max-rank-routed=8192` 等于 STL 总面数，因此该测试证明数值一致性，不证明最大 rank 几何内存已下降；独立四卡性能及更大模型内存仍需另测。

**代码回归与定版审查最多使用 D96。** 按[变更范围](../../Tools/regression_selection.md)先选小球或 D48。规模复核使用 [T72](../../Tests/Preprocess/T72_eb_scale.py) 与 [T76](../../Tests/Core/T76_d96_mapping.py) 共用的五层六面缓冲球体。球直径 12，最细层格宽 0.125。L0 的 192×96×96 是全域格数。T72 核查 1／2／4 rank 写包、4／1／2 rank 交叉回读和双卡两粗步。T76 采用[四卡默认分区](../../Source/README.md#静态分区的专项验证)，核对实际块归属、通信和三次独立计时。D144、D192 只保留历史资料，以下研究方案不纳入代码审查。

`--export-center-plane` 在求解结束时写出 `center_y.xdmf`（`x-z`）和 `center_z.xdmf`（`x-y`），两者均为末步瞬时宏观场；载荷采样由 `--load-interval` 控制，当前 Re=250 稳定性检查须用 `--load-interval 1`。历史稀疏采样不能用于逐步波动复核。

分层接口采用守恒体积拆分／合并，Surfel 只在最细有效区生效。相邻层固定 2:1，每个子区距父层边缘至少两父格；物理补丁宽度和界面位置须按案例收敛确定。x 向速度入口／固定密度出口与 y/z 周期组合的缓冲只施加于 L0。详细数值关系见[IBM 方法](../../Source/IBM/METHOD.md)和[并行步序](../../Source/IBM/PARALLEL_SCHEDULE.md)。

保留的历史 JSON 文件是相应输入和构建下的测试证据，不自动证明后续源码版本的物理精度。已被修复版本替代的早期试算，以及未采纳或已回退的候选记录，不再放在当前测试目录；这些记录可从 Git 历史追溯。当前失败的界面敏感性证据仍保留，不能将其视为物理验收通过。

旧版与候选求解器的单次短步窗对照脚本 `T55_l5_speedup.py` 已从现行测试目录移除；[原始计时及位级记录](v13_d96_l5_speedup_20261204.json)保留。复现旧对照需检出相应历史源码并重建两个二进制。

## 开放侧面开发门槛

`sphere.boundary_y=far_field` 和 `sphere.boundary_z=far_field` 配合 `geometry.is_periodic=0 0 0` 生成 V25 包；x-low 采用速度入口，x-high 采用固定密度出口。`T61_side_far_field_sphere.py` 使用小球四层包运行 0／1／2／10 粗步、1／2／4 rank 的整场逐位检查。[历史边界记录](v15_velocity_density_refined_bits_20261210.json)使用重新链接的求解器和契约程序。该结构门槛不等于 Re=250／300 的物理验收；侧面距离、反射和长程升阻力仍需对照。

将球体输入改为 `sphere.boundary_y=symmetry` 和 `sphere.boundary_z=symmetry`，保持 `sphere.inlet_outlet=1` 与 `geometry.is_periodic=0 0 0`，可生成 y/z 四面镜面对称的 V25 分层包。本对照的对称面不设置海绵层。`T61_side_far_field_sphere.py --side-symmetry` 使用相同小球四层网格检查 0／1／2／10 粗步的 1／2／4 rank 全层逐位一致。

[D96/Re=300 对称侧面长程记录](v13_re300_d96_side_symmetry_t100_20261210.json)使用 0.001 初始扰动、无海绵层、x 速度入口／密度出口和 y/z 四面镜面对称，4 卡完成 12,000 粗步至 `t*=100`。除 `Header` 和 `Complete` 外，新旧 1.5 GB 案例包的静态文件逐字节相同；最终 x-z、x-y 中心截面各有 106,752 个真实分层网格单元。小球四层的 [0／1／2／10 步多卡逐位记录](v13_side_symmetry_refined_bits_20261210.json)通过。与 V15 远场侧面的 [同窗对比](v13_vs_v15_re300_d96_side_boundary_20261210.json)使用 `t*=80`～100 的 121 个载荷样本：平均 `C_D` 为 0.663995／0.664295，标准差为 0.001822／0.008491；平均 `C_{L,y}` 为 -0.068074／-0.067954。对称侧面明显增大阻力波动，后期均值接近。两次可执行程序哈希不同，且侧面物理条件不同；这是边界敏感性证据，不是球体物理验收。

[V15 无缓冲 D96/Re=300 边界稳定性记录](v15_re300_d96_no_sponge_boundary_20261210.json)保存了旧入口在第 600 粗步出现非正分布函数、修正入口跑满 12000 粗步的对照。它验证此工况的长程状态有效性，不代替球体载荷和声学反射率验收。

[速度入口／密度出口 D96/Re=300 记录](v15_re300_d96_velocity_density_t100_20261210.json)使用同一无缓冲 V15 包和 0.001 初始扰动，四卡完成 12000 粗步、`t*=100`，并输出 x-z、x-y 真实分层网格中心截面。该算例在新边界下重新计算，不能把它与旧入口长程记录视为仅改变网格或扰动的对照；载荷仍属待验收诊断。

[V15 无缓冲四层逐位记录](v15_no_sponge_refined_bits_20261210.json)覆盖 0／1／2／10 粗步 × 1／2／4 rank，核对所有层有效区的 19 个分布函数。

`T61_side_far_field_sphere.py --sparse-sponge` 生成 V25 小球包，其中 x-min 与 y-min 两个 L0 贴边缓冲区在角部重叠，同样检查 0／1／2／10 粗步与 1／2／4 rank 的全层分布函数逐位一致。V25 的强度场由前处理预计算并按块保存，具体输入见[前处理说明](../../Source/Preprocess/README.md)。这项短程检查也不代替反射率、载荷和网格敏感性验收。

给 T61 传入 `--solver /path/to/lbm3d_solver_contract` 时，还会用生产程序检查有效包可启动，并分别对 V25 无缓冲或稀疏缓冲构造首层 patch 重叠的坏包，确认读包阶段拒绝。该检查验证 L0 patch 隔离约束；Surfel 格点与支撑留在最细有效区的约束由读包时的静态记录检查负责。

### T34 和 T61 退出取证

开发测试默认把启动命令、工作目录、GPU 映射、预期与实收字节数、全场摘要和返回码记入 T34 的 `result.json`。T61 的对应文件在 `bitwise/` 下。首个失败项保存在 `failed_run`，启动后驱动自身被中断时可先查 `active_run` 与同名日志。使用同次构建的合约程序。程序在各自的 `amrex::Finalize()` 返回且 `MPI_Finalized` 检查通过后输出 `REFINED_SURFEL_EXIT`，记录 rank、PID 和本进程的 AMReX 结束耗时（微秒，含 MPI）。根进程的 `REFINED_SURFEL_PASS` 只确认其本地检查。缺少任一 rank 的退出记录、出现已知注销超时日志或启动器异常均判失败。请保留原目录，用新目录复测。

单机 Linux 和 Open MPI 4 环境可提前开启进程追踪。需要 `strace` 和同一 MPI 安装的 `mpicxx`。从源码根目录运行下列命令，其中三个环境变量分别指向前处理、验证构建的小球合约程序和生产求解器。

```sh
trace_dir=$(mktemp -d)
mpicxx -std=c++17 -shared -fPIC Tests/Core/mpi_exit_trace.cpp -o "$trace_dir/exit.so"
python3 -B Benchmarks/RefinedSphere3D/T61_side_far_field_sphere.py \
  "$PREPROCESS" "$CONTRACT" "$trace_dir/run" --solver "$SOLVER" \
  --sparse-sponge --mpi-exit-trace "$trace_dir/exit.so"
```

追踪只向合约程序加载 PMPI 库并启用 PMIx 客户端诊断。每个 rank 的 PID、MPI 调用、PMIx 注销回调、启动器状态与内核回收记录须一致。要求 PMIx 提供可识别的 `finwait_cbfunc received` 记录（已验证 4.1.2），缺失或重复均不通过。普通运行不主动开启 PMIx 日志，不能证明客户端已收到回调。输出包含 `*.wait.log` 和每项的 `exit_trace`。追踪会改变时序，不计入性能结果。

[V17 四层 GPU 检查记录](v17_small_face_sponge_gpu_20261209.json)包含 12 组全层逐位检查。

[V17 同步源码复测记录](v17_side_far_field_exact_source_20261210.json)使用已同步本地 C++ 源文件的工作站副本，重新检查 0／1／2／10 粗步 × 1／2／4 rank 的全层逐位一致性；包重叠拒绝检查也通过。

[V16 四层 GPU 历史检查记录](v16_small_sparse_sponge_gpu_20261209.json)保存旧矩形区与全局封顶规则的 12 组全层分布函数哈希。

历史 D96 Re=300 对照记录保存于 [V17 与旧版计时](v17_re300_d96_legacy_vs_faces_20261210.json)：六面 V17 缓冲覆盖约 2.64 倍格点，单步时间与旧 x 向缓冲近似相同。旧版运行脚本已移除；此记录仅作为性能背景，不作为新路线的可复现验收脚本。

[V17 D96 Re=300 六面缓冲对照记录](v17_re300_d96_legacy_vs_faces_20261210.json)：4 卡均完成 12,000 粗步，至 \(t^*=100\)。在 \(t^*=80\)～100 的 121 个载荷样本中，V15／V17 的平均 \(C_D\) 为 0.664486／0.664664，平均 \(C_{L,y}\) 为 -0.068068／-0.068072。缓冲格点占 L0 的 12.5%／33.0%；V17 的单分量 FP64 原始强度数据为 37,380,096 字节。两包的 114 个共有静态文件逐字节一致，长程与计时均使用同一二进制。交替运行的两次 10＋50 步纯推进计时中位数为 0.119128／0.119051 秒／粗步，V17 快 0.07%，小于各组两次测量的波动，不能认定存在性能收益。末态两个中心截面均已导出。此对照同时改变缓冲覆盖范围；载荷接近也不等于物理精度或声波反射验收通过。

[D96 Re=300 旧缓冲／矩形稀疏缓冲对照记录](v16_re300_d96_legacy_vs_sparse_20261209.json)：4 卡均完成 12,000 粗步，121 个末期样本位于 (t^*=80)–100。旧／新两组的平均 (C_D) 分别为 0.664486／0.664664，平均 (C_{L,y}) 分别为 -0.068068／-0.068072。旧 x 缓冲覆盖 L0 的 12.5%，新六区缓冲覆盖 33.0%。交替顺序的四次纯推进计时中位数为 0.214944／0.218279 秒／粗步，新方案在本轮约慢 1.55%；不能据此拆分区域范围与稀疏表示各自的性能贡献。两包 114 个共有静态文件逐字节一致，两组均使用同一 V16 二进制；末态两个中心截面均已导出。末期窗口只包含约两个完整升力周期，载荷接近不等于 Re=300 物理验收通过。

[同区域实现计时记录](v16_re300_d96_sponge_implementation_control_20261209.json)：让之前的 Type II 二进制与 V16 二进制读取同一 V15 x 缓冲案例包，各做两次 10＋50 步计时，分别得到 0.216507 和 0.217171 秒／粗步，V16 在本轮慢 0.31%，处于重复测量波动范围。该控制测试仅比较短步窗实现开销，不提供整场数值一致性或新版六区缓冲的物理验收。

[D96 Re=300 零缓冲诊断记录](v16_re300_d96_zero_sponge_diagnostic_20261209.json)：4 卡、12,000 粗步、目标 (t^*=100)。这一轮曾将对照组错误地设为完全关闭缓冲；它不是局部黏度缓冲与矩形稀疏缓冲的目标对照。零缓冲组在第 600 粗步、(t^*=5) 出现无效分布函数；矩形稀疏缓冲组完成长程，(t^*=80)–100 的均值为 (C_D=0.664664)、(C_{L,y}=-0.068072)。两组 114 个共有静态文件逐字节相同。该记录只用于诊断关闭缓冲后的稳定性，不能说明两种缓冲方案的载荷或性能优劣。

[本轮 V15 小球位级记录](v15_small_side_far_field_regularized_gpu_20261209.json)保存 12 组多卡检查的整场哈希；该记录没有长程载荷判据。

## D96 分区验证

`python3 Benchmarks/RefinedSphere3D/generate_d96_box_wake.py /tmp/d96 --tagged` 生成六面缓冲、近壁及尾流加密的前处理输入。进入新目录运行 `exaflow_preprocess --config preprocess.inputs`，由 AMReX 生成分块并写出 `tagged.txt`。为保持原有对照，该输入显式关闭固体粗化。省略 `--tagged` 时复用 T34 冻结的 [D96 分块](sphere_d96_box_layout.txt)，通过原生 `inputs` 文件进行历史复现。使用验证构建按[默认分区诊断](../../Source/README.md#自选分层案例的通信诊断)核对四卡日志。正式计时须关闭剖析，固定输入、构建和硬件，单独记录 10+20 步时间窗。T76 加 `--default-mapping-only`，见[选测说明](../../Tools/regression_selection.md#默认分区下的选测)。

### 用 ParaView 读取终态 HDF5 输出

在带并行 HDF5 的求解器上，给 `T35_re250_sparse.py` 追加 `--export-center-plane --export-surfel-density`。追加 `--export-volume` 可同时写出三维体场。三个导出开关可独立使用，统一使用 XDMF + Parallel HDF5。对 `volume.xdmf` 先按 `fluid_valid = 1` 过滤。打开 `center_y.xdmf`（x-z）、`center_z.xdmf`（x-y）和 `surface.xdmf`，各自保留同目录同名的 `.h5`。前两项的密度、速度为单元量，第三项的密度为面元质心处流体侧重构值。[验收记录](../../Tests/Reviews/hf12_20261213.md)列出选面位置与回读方法。

要输出时间序列，在选中的 XDMF 导出开关后加 `--export-interval 100`。例如 `--export-center-plane --export-surfel-density --export-interval 100` 每 100 个粗步采样双截面和球面，同时保留起点和终点。追加 `--export-volume` 可同步写体场。时间序列记录入口摘要和数据文件大小，避免在求解后由单进程再次读取整段 HDF5 数据。


### 网格生成与历史对照

新增常规案例使用[命名物理区域](../../Examples/InputNames.md#用物理坐标指定加密区域)。原有尾流布局保留为精确回放数据。D96 冻结布局沿用 T34 的 SHA-256，禁止由当前生成器覆盖。独立研究使用的 [sphere_layout_reference.py](sphere_layout_reference.py) 只服务于已冻结的布局核查和网格、计算域及 L5 敏感性变换。T38、T42、T44 等研究脚本依赖这些特定布局和参考判据，不参与安装版生产程序的网格生成。

### 离线研究布局

直径方向格数按 `12 / 最细格宽` 计算。T42、T44 和 L5 敏感性研究的基网格宽为 2，L4 为 D96，L5 为 D192。T56 基网格宽为 1，L3 即 D96。T42、L5 敏感性和 T45 的完整生成均超出 D96 上限，保留脚本供核对旧结果，禁止生成或运行。T45 现行单测用 D48／D72／D96 等比缩小的布局核对物理补丁，并读取 `D96-V25.Header`。旧版三档探测头与 V24 读取器对应提交 `709cb45e`，三项历史回放及其原始判据见 `1ea4a0ed`。

普通案例使用前处理配置中的 `refinement.mode = regions` 或 `layout`。T38、T41、T42、T44、T45 和敏感性研究共用 CPU 安装包中的 `lbm3d_layout`。将安装目录的 `bin` 加入 PATH，或把 `LBM3D_LAYOUT` 设为该文件的绝对路径。脚本直接调用该程序，不要再套一层 mpirun。无需为每个案例编译。工具缺失会报错。

[布局适配器](../../Tools/amrex_layout.cpp)使用 AMReX 进行切块、合并、去重、投影、差集及层级校验。Python 负责物理坐标换算、研究工况、采样和记录读写。T45 使用 D192 坐标系下的 8 格采样宽度。不同分块方式可以保持相同覆盖，但块编号、记录顺序和分区可能变化。复现旧的逐块结果请使用原布局文件与对应包。重新生成布局后须重新前处理，不要沿用原块号、清单或断点。
