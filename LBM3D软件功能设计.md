# exaflow 求解器软件功能设计

## 1. 文档定位

本文描述软件职责和接口。定位及验收范围见[项目目标](项目目标.md)，开发与定版遵循[开发规则](AGENTS.md)。[求解器说明](Source/README.md)记录实现，以下“已实现”仅表示代码路径存在，物理结论以对应候选和工况的验收记录为准。

软件服务于大学课题组的三维低马赫流动研究，目标马赫数 `Ma < 0.3`。AMReX 负责网格、块分布及 GPU 并行。生产前处理为 MPI/OpenMP CPU 程序 `exaflow_preprocess`，生产求解器为 CUDA/MPI 程序 `exaflow`；两者分别使用匹配的三维、MPI、双精度 AMReX 安装与构建目录。

固定浸入边界按 [P2-IBM-EB2](LBM3D实施任务.md#p2-ibm-eb2) 统一设计。CPU 前处理已从 EB2 生成 V20 几何记录与反射计划。早期版本的[跨分区回读](Tests/Preprocess/eb_package_20261212.md)已覆盖球体和非凸夹具。[GPU 反射推进和载荷](Tests/IBM/eb_gpu_20261212.md)已接入。[EB2 表面密度、规模测试与物理验收进度](Tests/IBM/eb_delivery_20261212.md)单独记录。

## 2. 总体功能与工作流程

```mermaid
flowchart LR
    A[案例与前处理输入] --> B[CPU 前处理]
    B --> C[V23 案例包]
    C --> D[CUDA 求解器入口]
    E[run.inputs] --> D
    D --> R[RunConfig 运行配置]
    R --> P[RunPlan 预检与分区计划]
    P --> S[RunSession 运行会话]
    S --> F[SingleLevelDriver]
    S --> HIER[FixedHierarchyDriver]
    HIER --> G
    F --> G[LBM3D 数值核心]
    S --> H[按需诊断与输出]
    G <--> I[Halo 与域外边界]
    HIER <--> K[CoarseFineInterface 粗细网格界面]
    K <--> G
    S --> J[最细层 Surfel 修正]
    J <--> G
```

1. 前处理依据案例定义构造网格、四分量宏观初态和可选静态几何，逐层分布式写入案例包，全部完成后发布 `Complete`。
2. 求解器检查案例包，按本次 rank 与设备选择块映射，分布式读取本 rank 的初态；网格、几何、边界和单位约定以包内 `Header` 为准。
3. 求解器从运行输入读取无量纲 `physics.nu`、停止条件和诊断选项，把宏观初态转换为分布函数，从第 0 步推进。
4. `SingleLevelDriver` 或 `FixedHierarchyDriver` 控制初始化、推进和进度。核心实施碰撞、AA 流移、通信与边界。应用层按需组织诊断、科学场输出及精确断点。

案例包提供宏观初态与静态记录。[精确续算](Source/README.md#并行-hdf5-断点)另从断点恢复 19 分量 AA 原始存储、必要的奇步边界槽及各层时钟。

## 3. 功能需求

| 编号 | 功能 | 设计约定 | 当前状态 |
| --- | --- | --- | --- |
| F01 | 案例前处理 | 通过 `PreprocessCase` 和 `InitialMacroWriter` 生成 `ρ、u_x、u_y、u_z`；支持均匀场，开发案例可选择编入 TGV、方管和球体。逐层写入并释放暂存场。 | 已实现 |
| F02 | 案例包读写 | 包头记录网格、几何、无量纲单位、边界和体积力，不记录前处理 rank 归属；读取时检查完整标记与格式，按本次映射分布式加载。 | 已实现；支持现行 V4/V7/V9/V10/V17/V20 路线 |
| F03 | 单层流动计算 | D3Q19、三阶速度平衡态、BGK、原地 AA；一份 19 分量分布函数和一层 ghost 常驻。 | 已实现；三阶构建的受影响物理判据待重验 |
| F04 | 固定局部加密 | 相邻层 2:1，细层为固定嵌套或稀疏矩形块；每个父步递归完成两个子步，并在界面做逐方向守恒体积传递。 | 已实现；全细参考按候选层间算法和分辨率分别核验 |
| F05 | 域外边界 | 周期、静止无滑移、镜面对称；x-low 速度入口、x-high 固定密度出口；y/z 成对开放远场。逐轴周期面必须成对并与 AMReX 几何一致。 | 已实现数值路径；开放边界的物理验收未完成 |
| F06 | 均匀体积力 | 非海绵格点按半步冲量修正物理速度并使用 Guo 力项；开放边界与体积力不可组合；固定层级驱动器当前拒绝非零体积力。 | 单层已实现；[三阶方管 T14](Benchmarks/SquareDuct/validation_20261213.json) 已有记录 |
| F07 | 固定 EB2 边界 | 前处理保存几何、流体体积/质心及反射目标输运计划；最细层通过独立单步修正接口执行反射输运、载荷诊断和可选的顶点密度输出。 | 短程结构与多卡位级门槛已通过；球体 Re=250/100/300 物理验收未完成 |
| F08 | L0 静态缓冲 | V17/V20 从六个贴边面的显式厚度生成稀疏强度场；L0 碰撞使用 Type II 吸收项，正强度格点排除 Guo 力。 | 已实现结构与数值路径；吸收效果及球体边界敏感性未完成物理验收 |
| F09 | 运行控制 | `physics.nu` 必填；使用 `max_step`、`stop_time` 或壁钟限制设置停止条件，并可设置进度间隔。 | 已实现 |
| F10 | 运行诊断 | 按需输出密度、动能、正性、复合质量/动量、终态紧凑摘要、宏观截面、稀疏点和探针时间序列；Surfel 可按间隔输出载荷，固定分层 Surfel 可在终态输出面片顶点密度。 | 已实现；各输出受相应单层/分层与案例约束 |
| F11 | 并行执行 | 求解器按本次 MPI rank 数由 AMReX 分配网格块；`HaloExchange` 只交换必需方向，使用主机暂存 MPI。 | 已实现普通 MPI rank 路线；不支持 AMReX team 共享 FAB |
| F12 | 验证钩子 | 固定步窗计时和 FIFO 有效区字节流仅在 `LBM_ENABLE_TEST_HOOKS=ON` 的验证构建中启用。 | 已实现；生产构建默认关闭 |
| F13 | 分组固定探针 | 每组独立指定点表、输出文件、L0 粗步采样间隔和宏观字段；组内点同步采样，组间可用不同间隔与字段。 | 已实现；T22 覆盖 1／2／4 rank 与跨层时间语义 |
| F14 | 续算与科学场 | Parallel HDF5 存放案例包、精确断点和科学场。截面、表面和体场可通过 XDMF 发布。 | 已接入，跨节点共享存储另验 |
| F15 | 湍流和壁面 | 可选 Smagorinsky、Spalding 平壁和固定 EB2 曲面反馈。 | 模型适用范围待验证 |

## 4. 模块职责与接口

| 模块 | 输入 | 输出与职责 |
| --- | --- | --- |
| `Preprocess` | 案例定义、网格及静态几何参数 | 生成各层宏观初态、稀疏缓冲和 Surfel 静态记录；不解释 AA 存储，不链接求解器核心。 |
| `CaseIO` | 案例包目录及本次网格映射 | 校验包头、静态记录和 `Complete`，读写逐层数据；不决定运行停止条件。 |
| `Application` | 案例包与运行输入 | 选择单层/分层入口、构造核心参数，决定诊断时机、判据与输出格式，并执行截面/探针采样；不实现碰撞、流移或通用状态指标归约。 |
| `Solver` | `SolverParameters`、`CaseDefinition`、`Geometry`、`GridLayout` | `SingleLevelDriver` 管单层生命周期；`FixedHierarchyDriver` 管固定层级、递归子步和进度；公开按需单层物理指标/状态检查与可复用的分层复合诊断。 |
| `LBM3D` | 初态回调、边界、体积力、可选稀疏缓冲 | 生成平衡态、编码存储、完成 AA 单步、Halo 和域外边界；提供只读物理分布函数访问器。 |
| `Refinement` | 各层状态和固定 2:1 布局 | 建立粗细界面方向路由，执行体积拆分/合并；暂存规模随界面面积增长。 |
| `IBM` | 最细层状态和预处理反射计划 | 在碰撞后采样并归并反射目标，修正 AA 槽，按需计算物体受力与力矩。 |

依赖方向为 `Preprocess → CaseIO/Case/Model`，`CaseIO → Case/Model`，`Solver → LBM3D/Refinement`，`IBM → LBM3D/Case/Model`，`Application → Solver/LBM3D/CaseIO/IBM`。核心不读取案例包；案例不自行解释 AA 奇偶存储分量。外部案例可通过安装目标 `LBM3D::solver`、`LBM3D::hierarchy`、`LBM3D::ibm` 和 `LBM3D::caseio` 复用相应能力。普通案例通过 `CaseDefinition` 初始化；直接修改 AA 槽的 `PopulationStepCorrection` 仅供经过奇偶步和 MPI 验证的高级物理模块使用。单层 `CheckPhysicalState()`、`ReducePhysicalStateMetrics()` 和分层 `CompositeStateSampler` 提供可选的只读诊断；分层采样器可直接接收 `FixedHierarchyDriver`，由层级对象提供层顺序与覆盖区并缓存计划。应用层仍决定诊断时机、失败判据和输出。

## 5. 数值状态和单步语义

默认存储为 FP32 `fMultiFab` 中的 `g_q = f_q - w_q`，其中 `w_q` 是全局静止平衡态 `ρ₀=1、u=0` 的权重；计算及宏观归约使用 FP64。`-DLBM_DISTRIBUTION_FP32=OFF` 只用于历史复现或明确专项调查。初始化把四分量宏观场转换为 D3Q19 平衡分布函数并编码；碰撞现场计算格点宏观量，不常驻整场密度或速度。

每个单步必须按当前 AA 相位读取 19 个物理方向、完成局部 BGK/可选力项或吸收项、写回唯一存储槽，并在相应时刻完成 Halo 和域外边界处理。偶步和奇步的存储方向及 ghost 时间语义由核心维护；诊断只通过 `PhysicalPopulationReader` 读取物理 `f_q` 或宏观量。`DistributionState()` 仅是归约容器，其原始分量不表示稳定的物理方向。读取器在下一次推进前有效，跨步诊断须重新取得。

固定层级中，L0 覆盖全域，细层可以局部覆盖。每级子区域距父边界至少两父格，Surfel 支撑必须落在最细有效区内。一个父步包含两个子步；只有完成同步后才作复合诊断。Type II 缓冲仅在 L0 碰撞时生效，首个细层 patch 与 L0 缓冲至少相隔一粗格。

## 6. 输入、输出和约束

用户接口以[配置参数](Examples/InputNames.md)为准。下文 `package.path`、`case.kind`、`physics.nu` 和 `lbm3d.*` 等为开发与原生接口名称，对照[参数映射](Examples/InputMapping.md)使用。

### 6.1 前处理输入与案例包

前处理至少需要 `package.path`、`case.kind`、计算域范围与周期性、基础网格规模；加密、球体和缓冲参数按案例增加。包头是网格、几何和 `dimensionless` 单位约定的唯一运行来源。分层包保存每层四分量 FP64 `InitialMacros`，V20 保存 EB2 静态记录，V17/V20 按需保存 L0 稀疏 `SpongeStrength`。全部文件完成后才发布 `Complete`；读取端拒绝不完整或不匹配的包。

V17/V20 每个缓冲面须显式给出 `sponge.<face>.thickness_cells`；未填写的面关闭。启用面的最大强度默认 `0.15`。前处理在重叠格点计算各面强度平方和的平方根，再用**实际覆盖该格点**的面最大强度封顶。旧宽度输入和旧包需要重新前处理，不提供运行兼容分支。

### 6.2 求解器运行输入

用户使用已安装的程序预检和运行。在工作目录准备好案例包和 `run.inputs` 后执行以下命令。

```sh
mpiexec -n 4 /path/to/lbm3d --check-config run.inputs
mpiexec -n 4 /path/to/lbm3d --config run.inputs
```

`physics.nu` 是无量纲黏度，运行时显式传入，不存于案例包。`max_step`、`stop_time`、`lbm3d.wall_time_limit_s` 用于停止；`lbm3d.progress_interval` 控制进度。网格块由前处理固定，求解器按本次 MPI rank 数建立块映射。所有 rank 均须能访问案例包目录。

### 6.3 诊断输出

可按需开启 `lbm3d.metrics_interval`、单层 `lbm3d.field_summary`、一或两张末态宏观截面、终态稀疏点 CSV、逐步探针时间序列和 Surfel 载荷输出。固定分层 Surfel 还可通过 `lbm3d.surfel_density_path` 输出终态 `.pvtp/.vtp` 面片及顶点密度；该输出要求案例包包含面片几何。分层探针在共同物理采样时刻输出，采样位置绑定初始化时最细有效层；当前取所属格点瞬时宏观量，不做空间插值。常规运行不保存全场分布函数文件。验证构建的 FIFO 字节流只供测试在内存中比较，不作为生产结果文件。

### 6.4 分组固定探针

组属于求解器运行诊断，由应用层配置，不写入初值案例包；前处理仍只负责网格和静态物理输入。采用显式组名和每组参数，避免依赖组号或参数出现顺序：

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

- 每组输入沿用 `x,y,z` 点表；点按输入顺序取得稳定编号，启动时定位到最细有效层和所属 MPI rank，运行中不重新定位。组可以跨层；组内所有点采用相同的字段集合与输出时刻，不同组可以独立配置。组名唯一，每组须有非空点表、独立输出路径、非空且不重复的字段列表，以及不小于 1 的整数间隔。
- 本阶段字段限于 `rho`、`ux`、`uy`、`uz`；压力和压力扰动不加入探针选项。
- 所有组都以 **L0 粗时间步 `dt0`** 为采样基准；`interval_steps=N` 表示每完成 `N` 个粗步输出一次，`N` 为正整数。仅含细层探针的组也只在完整粗步结束后采样，不在细层子步中途输出。各层完成子步和粗细界面同步后，读取同一物理时刻的状态；默认不输出 `t=0`。
- 每组单独写一份 CSV，列含 `coarse_step,time,point,x,y,z,level,level_step,i,j,k` 和按 `fields` 顺序选择的宏观字段；其中 `level_step=coarse_step × 2^level`。同一时刻写齐本组所有点，按输入点序排列。写入临时文件，成功结束后发布；输出路径不得与其他组或现有采样输入、输出重合。现有 `lbm3d.probe_series_*` 单组入口也采用粗步间隔；其 `reference_step` 列保留名称但改为粗步计数，使用说明和 T22 已按这一时间语义更新。
- 实现上由应用层统一管理组计划和 MPI 汇聚顺序；数值核心与求解驱动器不解析组名、字段或文件路径。格点宏观量可沿用一次完整的局部矩计算，但 MPI 汇聚、缓存和文件列只包含该组选定字段，不新增整场常驻数组。探针仍取所属格点瞬时值；三线性插值另立需求，不在本项中混入。
- 验收覆盖单组粗步时间语义、多组不同字段与间隔、单层和跨层混合、仅含细层探针的组、AA 奇偶步、1／2／4 rank 输出逐字节一致、列顺序，以及空组、重复组名、重复字段、非法间隔和输出路径冲突。纯推进计时仍不与探针输出混用。

## 7. 关键校验与失败处理

- 构建时要求对应后端的三维、MPI、DOUBLE AMReX；CPU 前处理要求 OpenMP，CUDA 求解器要求 CUDA。遇到 `BL_USE_TEAM` 明确拒绝。
- 在写包、读包及核心构造入口校验网格覆盖、周期性与边界一致、初态有限与正密度、体积力合法、开放边界与体积力互斥，以及加密比、父边距和 Surfel 支撑范围。
- 稀疏缓冲系数须有限且非负，块与本地分布函数网格匹配；有缓冲时必须给出公共远场参考态。正强度格点同时排除 Guo 半步修正和碰撞源项。
- 初始化或推进失败后，不复用部分更新的原地 AA 状态；重新构造求解器。案例包缺失 `Complete`、格式或布局不匹配时在推进前失败，并指出原因。

## 8. 验证设计与能力判定

功能回归、数值一致性、物理精度和性能容量分别记录，不互相替代。与本设计直接对应的门槛如下；具体命令、工况及判据以 [测试说明](Benchmarks/TGV3D/TESTS.md)、[实施任务](LBM3D实施任务.md) 和各案例测试脚本为准。

| 变更范围 | 主要验证 |
| --- | --- |
| 生命周期、初态、AA 或分布函数诊断 | `T10_lifecycle_contract.py`、`T17_final_state.py`、`T08_gpu_smoke.py`；AA 内核或相位映射另跑 `lbm3d_aa_double_buffer_contract`。 |
| Halo、壁面、镜面对称、开放交线 | `T18_halo_exchange.py`、`T13_wall_boundary.py`、`T21_symmetry_mirror.py`、`T19_mixed_boundary_package.py`、`T24_open_boundary.py`，按受影响边界选择。 |
| 体积力、探针和案例包 | `T14_square_duct.py`、`T22_probe_series.py`、`T15_case_package.py`，按相应接口选择。 |
| 固定加密与稀疏 Surfel | `T27_fixed_refinement.py`、`T28_four_level.py`、`T30_four_level_physics.py`、`T33_sparse_sphere.py`、`T34_sparse_sphere_bits.py`；层间时序另跑 `T31_sparse_diagonal_gap.py`。 |
| L0 缓冲和侧面远场 | `lbm3d_sponge_force_exclusion`、`lbm3d_sparse_sponge_contract`、`T62_sparse_sponge.py`、`T61_side_far_field_sphere.py` 及相应响应测试。 |
| 推进性能 | `SquareDuctScaling` 的 128/256/512 三档，1/2/4 卡，10 步预热后测 50 步纯推进；仅报告 2/4 卡效率。 |

三阶方管已完成对应版 T14。Re=1600 TGV 与分层全细参考按构建分别记录，保留历史二阶结果和小补丁失败。固定球体 Re=250／100／300、开放边界和吸收层的物理验收仍未完成。

## 9. 后续功能边界

当前生产程序支持固定凸体和非凸体 EB2 边界。动态重网格、非均匀或时变体积源、零方程 VLES、运动边界及滑移接口尚未交付。[旋转球研究](Benchmarks/RotatingSphere/README.md)与生产实现分开验收。

### 9.1 零方程 VLES 与壁面函数

按[执行方案](Source/TurbulencePlan.md)先验证 Smagorinsky LES、Spalding 平壁和试验性 EB2 曲面反馈，再扩展零方程 VLES。默认 `laminar` 与 `resolved`。正系数 LES 暂不支持 Type II 海绵。各模型组合见[输入与限制](Examples/InputNames.md)。

下一阶段采用 Han & Krajnović 尺度抑制函数、零方程亚格子湍流模型与壁面函数。当前未实现。沿用[原文式 (4)、(6)](https://publications.lib.chalmers.se/records/fulltext/local_153097.pdf) 的尺度定义与抑制函数形式。零方程尺度估计、基准涡黏度及壁面耦合由项目独立设计。原文基于输运模型的常数需要重新评估。

- **体内闭合**。候选为 `ν_t = F_r ℓ_m² |S|`。先独立确定混合长度、积分尺度和耗散尺度。对无壁周期域、附壁流和自由尾迹分别说明长度来源。网格截断尺度取各层实际格距乘以模型系数。若基准黏度已含网格宽度平方，须先检查乘以抑制函数后的细网格极限。零应变直接回到分子黏度，避免未定义的尺度比。
- **格点接口**。优先复用 CellCollision 与 EffectiveTau，验证含力非平衡矩和有效松弛时间的自洽关系。AA 推进与 IBM 碰撞后采样使用同一闭合。核对海绵、静态长度数据和层间单位转换。局部闭合以不增加每步场交换为目标。
- **壁面接口**。由边界模块按采样点相对壁面的切向速度、法向距离和分子黏度确定目标剪切应力。明确其与已有反射动量的差额，保证切向应力只施加一次，法向不穿透且流体动量变化与壁面载荷相符。Surfel 使用同源 EB2 几何。独立记录采样点的 y⁺ 分布、无有效采样点的处理和远程采样字节数。
- **验证顺序**。先用无壁周期 TGV 比较能量谱和耗散，再用充分发展湍流通道检验摩阻与速度剖面，最后检查分离尾迹和跨层统计。按同一输入核对关闭模型时的回归、1／2／4 卡一致性、单步时间与强弱扩展。
