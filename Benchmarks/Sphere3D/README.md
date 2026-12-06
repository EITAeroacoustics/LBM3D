# Sphere3D 静态 Surfel 案例包

本目录验证 P2-IBM 前处理和单层 Surfel 试算。`case.kind=sphere_static` 在域中心生成静止球体三角面，按网格块裁剪为 Surfel。`sphere.radius` 必填，`sphere.subdivisions` 默认 3；`sphere.center_x/y/z` 可指定球心的物理坐标，未指定的轴取计算域中心；它从八面体开始，每级把每个三角面分为四面。可选 `sphere.ux/uy/uz` 设置初始均匀速度（默认 0）。全周期时写 V6 案例包；`sphere.inlet_outlet=1` 时设置 x-low 远场速度特征入口、x-high 固定密度出口及 y/z 周期，默认写 V7 包；指定正的 `sphere.sponge_width_cells` 后写 V8 包。`sphere.outlet_density` 默认 1。球体流动／载荷仍未通过物理验收。

Re=250／300 的非轴对称及脱涡试验可在前处理输入中设置 `sphere.wake_perturbation_amplitude`，以指定速度幅值在球后 `1.5D` 附近生成局域、横向无散度的初始扰动；入口保持均匀。默认 0，Re=100 对照使用未扰动初场。该扰动只用于可复现地触发失稳，不改变求解器或壁面算法。

后续物理验收一次只推进一个 Re：当前先完成 Re=250 的分辨率、球面剖分和域尺寸检查，达到阻力及横向载荷门槛后再开展新的 Re=300 试算。已完成的 Re=100／300 结果保留为历史试算。Re=300 的更大偏差与分辨率不足相容，但现有结果尚不能排除边界及 Surfel 数值误差。

[Re=250、D=8 扰动试算](re250_d8_velocity_scatter_trial_20261203.json)使用 `U∞=0.1`、初始扰动幅值 `0.001`，运行到 `t*=100`；`t*=60–100` 的平均 `C_D=0.9368`、横向平均 `C_L=0.00028`。相对公开 `C_D≈0.701`，阻力高约 34%，也未出现参考中的显著非轴对称稳态升力。该分辨率和运行时长不满足 Re=250 物理验收；需继续区分演化时间不足与边界离散、网格分辨率影响。

[Re=250、D=12 扰动试算](re250_d12_velocity_scatter_trial_20261203.json)将球径提高到 12 格、局域初始扰动幅值设为 `0.01`，运行至 `t*=150`。`t*=100–150` 的 `C_D=0.81054`、`C_L=0.03218`；窗口两半的阻力和横向升力均值差分别约为 `2.2×10⁻⁵` 和 `6.2×10⁻⁵`，表明这一时间窗已基本稳定。相对公开 `C_D≈0.701`、`C_L≈0.059`，阻力高 `15.6%`、升力低 `45.5%`，因此仍未通过 Re=250 物理验收。D8 与 D12 的初始扰动幅值不同，不能把两档升力差直接解释为网格收敛；后续需在相同扰动协议下继续细化。

![Re=250、D12 球体阻力与升力时间历程，阴影为统计窗口](re250_d12_loads_20261203.png)

[Re=300、D=8 扰动试算](re300_d8_velocity_scatter_trial_20261203.json)运行到 `t*=140`；`t*=80–140` 得平均 `C_D=0.8909`、平均 `C_L=0.0393`，未观测到足够的周期上穿零点，故不报告 Strouhal 数。相对公开 `C_D≈0.657`，阻力高约 36%；横向力尚在变化，不能将平均值视为充分发展的周期态。此试算也未通过物理验收。

在 GPU 工作站的验证构建中，执行：

```sh
python3 Benchmarks/Sphere3D/T20_surfel_package.py \
  /path/to/lbm3d_preprocess /path/to/lbm3d_surfel_package_contract \
  /tmp/lbm3d-surfel-package-test
```

脚本分别以 1、2、4 rank 生成 24³ 周期盒、半径 5 的临时球体包，再以 1、2、4 rank 读取每个包，比较网格块、流体格、方向记录、交叠记录和逐值哈希。球面跨越七个网格块；包含无 Surfel 的块，检查重新分区读取时不会漏掉空块。另以单个网格块分别运行 1、4 rank，核对三个无块 rank 参与线程数集体调用后，写出的 Surfel 文件逐字节相同。读取时按当前块到 rank 映射重建支撑格路由，并强制以交错映射验证多卡远程支撑。`T21_surfel_transport.py` 逐方向检查源格扫掠体积不超过流体体积、静止场逐格详细平衡；`T22_surfel_step.py` 用非均匀分布函数检查无碰撞单步的质量、流固冲量和固体格写入。另检查半径 4.7、二级剖分球面。测试只覆盖静态凸球几何、CPU 输运账本与 I/O；非凸体积、多面首次碰壁、数值壁面与球体 Re=100／250／300 验收仍按[实施计划](../../LBM3D实施任务.md)推进。

`T23_surfel_aa_bits.py` 用初速 0.02 的 24³ 周期球体检查第 0／1／2／10 步的 1／2／4 卡整场 19 分量逐字节一致、体积加权质量相对初值漂移不超过 `1e-8`，并用案例包体积账本逐格逐方向核对第 1 步物理分布函数（最大绝对误差不超过 `1e-8`）。它还以 `ibm.load_interval=1` 检查流体作用在球体上的流向力为正、横向力和力矩接近零、1／2／4 卡载荷一致：

```sh
python3 Benchmarks/Sphere3D/T23_surfel_aa_bits.py \
  /path/to/lbm3d_preprocess /path/to/lbm3d /tmp/lbm3d-surfel-aa-test
```

这是固定无滑移路径的并行正确性门槛，不代替 Re=100／250／300 的入口／出口、尾流和载荷物理验收。

`T24_open_boundary.py` 另用 V8 均匀流检查 0／1／2／10 步、入口／出口球体检查 0／1／2／10／50 步的 1／2／4 卡整场逐字节一致。均匀流包含非零横向速度，用解析平衡态检查边界重构；球体检查入口特征关系 `u_x+c_s(ρ/ρ₀−1)=u_∞` 与出口密度。另在奇步通过物理场接口读取入口、出口截面，覆盖 AA ghost 中的入射分布函数。GPU 工作站 29 次运行全部通过：整场 19 分量跨 rank 逐字节一致，均匀场最大绝对误差 `1.81e-10`，球体边界特征关系和出口密度最大残差 `5.11e-10`。测试证据见 [V8 缓冲层短程记录](open_boundary_sponge_evidence_20261203.json)，工作站临时目录为 `/tmp/lbm3d-t24-sponge-v8-release-20261203`：

```sh
python3 Benchmarks/Sphere3D/T24_open_boundary.py \
  /path/to/lbm3d_preprocess /path/to/lbm3d /tmp/lbm3d-open-boundary-test
```

出口横向速度当前取给定入口横向速度；球体验收工况取零。可用 `sphere.sponge_width_cells` 明确两端二次缓冲层的宽度，默认 0（无缓冲层）；正宽度写入 V8 案例包。层内 BGK 后的分布函数按最大强度 0.15 逐渐松弛到给定远场平衡态；远离两端的常规碰撞核不做这项修正。正式球体试验需在输入中指定足以覆盖出射扰动、但不触及球面和近尾流的宽度，并在网格加密时保持相同物理宽度。该缓冲层是抑制边界反射的候选数值处理，并非 Surfel 体积力，不能单凭稳定运行放行球体物理结果。

`T25_sphere_diagnostics.py` 对**完成**的运行日志计算球径对流时间 `t*=t U∞/D`、阻力系数 `C_D=F_x/[0.5 ρ∞ U∞² πD²/4]`、选定后期窗口的均值／波动／前后半窗差。传入单个中心 `y` 截面时，脚本从球后中心线的首个负到非负流向速度过零点计算回流长度 `L/D`；没有过零点则返回 `null`。脚本拒绝不完整或指标中出现非物理值的运行。示例：

```sh
python3 Benchmarks/Sphere3D/T25_sphere_diagnostics.py /path/to/solver.log \
  --diameter 12 --speed 0.1 --start-tstar 10 \
  --center-x 64 --center-z 32 --plane /path/to/center-y.csv
```

`T26_sphere_run.py` 将 CPU/MPI 前处理、1／2／4 卡求解和上述诊断固定为可复核的一次运行。前处理直接由 MPI 启动，不使用 GPU rank 包装器；`--preprocess-ranks` 可独立指定其 rank 数，`OMP_NUM_THREADS` 可设置每个前处理 rank 的线程数，未设置时使用 1。输入明确指定网格、球径、球心、Re、速度、缓冲宽度与后期统计起点；脚本保留输入、日志、中心截面和带二进制／输入哈希、最小正流体体积分数与 GPU Arena 峰值的 `result.json`，完成后删除临时四分量宏观初态包。运行示例：

```sh
python3 Benchmarks/Sphere3D/T26_sphere_run.py \
  /path/to/lbm3d_preprocess /path/to/lbm3d /tmp/sphere-re100-d8 \
  --cells 256 128 128 --diameter 8 --center 64 64 64 \
  --speed 0.1 --reynolds 100 --steps 2400 --start-tstar 20 \
  --ranks 4 --sponge-width-cells 16
```

若构建启用 `LBM_ENABLE_TEST_HOOKS`，可加 `--measure-step-time` 在同一案例包上另跑 10 步预热、50 步测量。该计时运行关闭每步载荷与场诊断，结果写入 `timing.log` 和 `result.json`，不含前处理、初始化和最终截面输出。

Re=100 的物理对照优先使用 [Kim–Kim–Choi 的球体阻力数据](https://electronicsandbooks.com/edt/manual/Magazine/J/Journal%20of%20Computational%20Physics/Volume%20171/1/6.pdf)（`C_D≈1.087`）及 [MFIX-Exa 的球体基准](https://mfix.netl.doe.gov/doc/mfix-exa/guide/latest/tutorials/fluid/steady-flow-around-sphere.html)（回流长度约 `0.88–0.89D`）。后者采用上游 8D、下游 16D、横向半宽 8D 的大计算域并做网格研究。当前小域试算仅用于边界稳定性筛选；正式物理验收须核查上下游位置、横向周期镜像、缓冲层位置、球面剖分和网格收敛。Re=250／300 还须检查非轴对称稳态或周期脱涡及对应载荷频率。

[Kim–Kim–Choi (2001)](https://electronicsandbooks.com/edt/manual/Magazine/J/Journal%20of%20Computational%20Physics/Volume%20171/1/6.pdf#page=16) 的球体计算域为 `−15D≤x≤15D`、径向远场 `15D`，但球体段落未明确说明外边界条件。[Kim–Choi (2002)](https://electronicsandbooks.com/edt/manual/Magazine/J/Journal%20of%20Fluid%20Mechanics/2002%20Volume%20461/S0022112002008509.pdf#page=5) 在同尺寸的圆柱坐标域对入口和远场指定来流，对出口使用对流条件。[Kim–Kim–Choi (2001) 的笛卡尔网格复核](https://electronicsandbooks.com/edt/manual/Magazine/J/Journal%20of%20Computational%20Physics/Volume%20171/1/6.pdf#page=18)在 Re=250 给出 `C_D=0.706`、`C_L=0.061`。当前试算采用球心上游 `8D`、下游 `24D`、横向周期半宽 `8D` 和固定密度出口。计算域及已报告的边界模型不同，高 Re 载荷差异须结合域尺寸敏感性解释，不能只归因于 Surfel 离散。

`T25_sphere_diagnostics.py` 还输出横向升力均值、波动及候选脱涡 Strouhal 数。载荷先以一个球径对流时间的滑动窗口平滑，再由后期窗口中选定升力分量的上穿均值周期求频率；至少需要五个周期且周期变异系数不超过 `0.2`，否则只记录变异系数而不报告 Strouhal 数。Re=250／300 对照目标为 Kim–Kim–Choi 的 `C_D=0.701, C_L=0.059` 与 `C_D=0.657, C_L=0.067, St=0.134`；这些是后续验收参考，不表示当前代码已经达到。

[Re=100、D=8 宽域试算记录](re100_d8_wide_pilot_20261203.json)使用 `256×128×128`、上游到球心 8D、横向宽 16D、缓冲层 2D、4 卡运行到 `t*=30`。`t*=20–30` 的平均 `C_D=1.3942`，回流长度 `1.173D`；相对上述参考分别高约 28% 和 33%。这表明仅增加计算域不能使当前一阶 Surfel 路径达到物理验收，下一步需比较壁面散射改进与网格细化。

[速度差散布候选的同条件记录](re100_d8_velocity_scatter_trial_20261203.json)得到 `C_D=1.3102`、回流长度 `0.977D`，对应参考误差仍约为 20% 和 11%。候选通过 1／2／4 rank 的短程整场位级与九组案例包重映射检查；更细网格、薄切割格的局部速度和 Re=250／300 尚待验收。

[候选版回归记录](velocity_scatter_regression_20261203.json)列出本轮 GPU 二进制哈希和 T20／T23／T24 的通过情况：九组写读 rank 组合、12 次 AA 整场逐字节对照及 29 次入口／出口检查均通过；偏置球体的面积加权力矩中心在 1／2／4 卡均与球心一致。新旧二进制在 T23 的全部 12 次短程运行中得到相同的整场存储摘要；改动力矩中心和默认关闭的初始扰动未改变这些分布函数结果。

[D=12 宽域散布试算](re100_d12_velocity_scatter_trial_20261203.json)将每个方向的物理尺度和缓冲层与 D=8 保持同比，使用 `384×192×192`、4 卡运行至 `t*=30`。`t*=20–30` 的 `C_D=1.1950`、回流长度 `0.930D`，阻力半窗口差 `−2.23×10⁻⁵`；GPU Arena 峰值 343–348 MB。最小正流体体积分数约 `4.05×10⁻⁴`，运行期间记录的密度和物理分布函数均保持正值。阻力相对参考仍高约 10%，不能据两档网格宣称收敛。

[D=16 宽域散布试算](re100_d16_velocity_scatter_trial_20261203.json)在 `512×256×256`、4 卡、相同归一化域尺寸下得到 `C_D=1.1525`、回流长度 `0.911D`，GPU Arena 峰值 771–773 MB。[D8／D12／D16 三档分析](re100_grid_convergence_trial_20261203.json)给出阻力表观阶 1.85、尾流表观阶 1.60，零网格尺度外推分别为 `1.0923` 和 `0.879D`，靠近上述公开参考。三档数据仍是试算证据，横向域尺寸、球面剖分、薄切割格局部速度及 Re=250／300 尚待检验。

[D=8 横向宽度敏感性试算](re100_d8_lateral24_velocity_scatter_trial_20261203.json)把 y/z 的周期宽度从 `16D` 增至 `24D`，其他物理与求解器设置保持一致；`C_D` 从 `1.31016` 变为 `1.30897`（−0.09%），回流长度从 `0.97744D` 变为 `0.97810D`（+0.07%）。在这一分辨率和后期窗口内，周期镜像对两项指标的影响小于网格离散误差。宽域独立 10+50 步纯推进计时为 `0.2596 s/step`；这不是原 `16D` 案例的性能对照。

三档网格都使用三级八面体球面剖分，因此它们对应同一个多面体模型。按三角面积和有向四面体体积直接求和，三级网格的面积、体积分别为解析球的 `98.7412%`、`97.6798%`；四级为 `99.6826%`、`99.4130%`。固定剖分的网格外推不能消除该几何误差；球体物理验收还需单独的剖分敏感性检查。

[D=8 四级剖分试算](re100_d8_sub4_velocity_scatter_trial_20261203.json)保持原 `16D` 横向宽度及相同的 `t*=20–30` 窗口，`C_D=1.31835`、回流长度 `0.98544D`；相对三级剖分分别增加 `0.63%` 和 `0.82%`。该尺度下剖分影响低于 D8 到 D16 的网格变化，但不能用一级剖分差替代剖分收敛。四级剖分的 10+50 步纯推进时间为 `0.3228 s/step`。

IBM 的 AA 写回槽所属网格块现由静态计划预计算，避免每步对每个槽重新查询全部网格块。[同案例包交错计时](surfel_writeplan_timing_20261203.json)使用相同的四级剖分、4 卡、Release CUDA `-O3 -DNDEBUG` 构建，分别用 1 卡和 4 卡前处理的包重复两次 10+50 步纯推进；新实现的中位时间分别下降约 `16.4%`、`17.3%`。T23／T24 的全部整场存储摘要与修改前相同。独立运行的绝对计时曾明显波动，因此性能结论限定为该交错对照，后续大规模案例还需重测。

![Re=100 固定三级球面剖分下阻力和回流长度的三档网格趋势](re100_grid_convergence_trial_20261203.png)

三档网格结果齐备后，用 `T27_sphere_convergence.py` 核对相同 Re、速度、归一化域尺寸、缓冲宽度、球心、rank 数与求解器哈希，输出阻力和回流长度的变化、表观阶与零网格尺度外推。外推仅作趋势诊断，不单独构成物理验收：

```sh
python3 Benchmarks/Sphere3D/T27_sphere_convergence.py \
  /path/to/re100-d8/result.json /path/to/re100-d12/result.json \
  /path/to/re100-d16/result.json
```

`T28_sphere_convergence_plot.py` 可将 `T27` 的 JSON 输出绘制为上图，横坐标为格子球径的倒数；图中的交叉标记是三点外推，不是额外一次计算。
