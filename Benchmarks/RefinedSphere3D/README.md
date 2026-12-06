# RefinedSphere3D 联合契约

三次完整长方体加密、最细层 D96 球面方案见[球体三次长方体加密网格](RECTANGULAR_GRID.md)。该方案用于下一轮结构与几何验证，尚未完成球体物理验收。

`T31_refined_sphere_bits.py` 使用默认 FP32 偏差存储，检查四层固定 2:1 加密与最细层 Surfel 同时启用时的短程数值数据流。它是 V11 案例包、AA/MPI 路由和复合质量的开发门槛，不是球体 Re=250 的物理精度验收。

测试使用 32³ 粗网格、物理区域 `[0,32]³`。L1、L2、L3 的有效 patch 各为 32³ 格，分别覆盖父层 `[8,23]³`、`[24,39]³`、`[56,71]³`。半径 0.75 的静止球位于 `(16,16,16)`，完全处于最细 patch 内；球径为 12 个最细格。x-low 是速度入口、x-high 是固定密度出口，y/z 周期。另生成同布局的全周期 V10 均匀场包，用于零 Surfel 回归。

V11 包先交给 `lbm3d_refinement_package_contract` 以 1、2、4 rank 重映射读取，核对每层宏观初态以及最细层 Surfel 方向和切割格计数。随后每个包分别运行 0、1、2、10 个粗步和 1、2、4 个 MPI rank。求解契约通过 FIFO 发送四层有效格的全部 19 个 AA 存储分量；脚本在内存中逐字节比较各 rank，不保存全场结果。检查子层步数 `n,2n,4n,8n`、同步物理时间、复合流体质量、Surfel 固体体积与每个粗步汇总的力和力矩。V11 生产程序还以 1、2、4 rank 跑 10 粗步，载荷和质量须与契约一致；V10 生产程序跑 1 rank。日志和摘要保存在运行目录，临时案例包在测试结束后删除。

[2026-12-03 联合测试记录](v11_bits_20261203.json)的结果为通过。V10 路径同时通过[四层结构回归](../Refinement/v11_regression_20261203.json)的 100 粗步门槛及[极薄补丁回归](../Refinement/v11_thin_regression_20261203.json)。极薄补丁仅验证路由不会越界；球体细层的物理厚度仍须由界面位置敏感性和载荷收敛确定。

运行命令：

```sh
python3 Benchmarks/RefinedSphere3D/T31_refined_sphere_bits.py \
  /path/to/lbm3d_preprocess \
  /path/to/lbm3d_refined_surfel_contract \
  /path/to/lbm3d_refinement_package_contract \
  /path/to/lbm3d \
  /path/to/new-run-directory
```

后续球体物理诊断须以粗层步长换算时间：`t* = coarse_step × coarse_dt × U / D_physical`。载荷系数也须使用实际来流速度 `U` 和物理球径 `D_physical`。单层球体脚本的 `dt=1` 或截面索引不能直接用于分层网格。

## T32：Re=250 分层球体试算

`T32_re250_refined.py` 使用 V11 前处理与生产求解器，默认采用单层 D12 试算的 384×192×192 粗网格、球心 `(96,96,96)`、物理球径 12、来流速度 0.1、Re=250。两层局部 patch 在各自父层的索引范围依次为 `[60,60,60]..[167,131,131]` 和 `[132,132,132]..[311,251,251]`；最细 `dx=0.25`，球径为 48 个最细格。默认只跑 80 个粗步，属于开发 pilot；不能据此宣称球体阻力、升力或尾迹已通过物理验收。

```sh
python3 Benchmarks/RefinedSphere3D/T32_re250_refined.py \
  /path/to/lbm3d_preprocess /path/to/lbm3d /path/to/new-pilot-directory
```

`--base-cells NX NY NZ`、`--coarse-dx`、`--sphere-diameter`、`--sphere-center CX CY CZ`、`--speed`、`--reynolds`、`--levels`、重复的 `--region LOX LOY LOZ HIX HIY HIZ`、`--subdivisions`、`--wake-perturbation`、`--sponge-width-cells`、`--ranks`、`--gpu-devices`、`--steps`、`--window-start-tstar` 和 `--window-end-tstar` 可调整案例。更改层数时须为每个子层给出一个 `--region`。默认三层的 `coarse_dt=1`，所以 `t* = coarse_step × 0.1/12`；最细层每个粗步推进 4 次。

脚本读取 `LBM_COMPOSITE_METRICS`、`LBM_IBM_FLUID_MASS`、`LBM_IBM_LOAD` 和最终的 `LBM_IBM_MASS`，按实际完成时间求 `coarse_dt`，用 `D_physical` 和来流 `U` 计算 `t*`、力和力矩系数。`LBM_COMPOSITE_METRICS` 是覆盖粗格后对最细层全部格点做整格体积积分的 lattice 指标，球内和切割格也按整格计入；其动量、动能不能当作真实流体控制体积积分。`LBM_IBM_FLUID_MASS` 只在已有指标采样步输出，扣除球内和切割格缺失的流体质量；终态另由 `LBM_IBM_MASS` 记录。`result.json` 分别保存 lattice 指标和流体质量时序，以及窗口统计、各层 patch 物理覆盖范围、二进制/输入哈希、GPU 信息与 Arena 峰值；`loads.csv` 仅保存载荷时序。案例包在成功后删除，默认不输出三维全场或截面。

显式传入 `--export-center-plane` 时，终态写出两份 ParaView 截面：`center_y.vtk` 将最高有效层的宏观量重采样到最细层均匀 x–z 坐标，粗层格值在对应细像素上复制；因此直接查看它的线框会误以为整个区域都是细网格。`center_y_actual_grid.vtk` 把这些值还原为不重叠的有效四边形单元，保留实际的 `1／0.5／0.25` 格宽，并提供单元字段 `rho`、`velocity`、`refinement_level` 和 `cell_width`；在 ParaView 选择 Wireframe 并按 `cell_width` 着色即可查看局部加密。另保存少量 `centerline_points.csv`／`centerline_values.csv` 用于尾迹速度检查。默认 D48 案例请求物理 `y=96`，实际取包含该位置的最细格中心 `y=96.125`。球体内部格点的宏观量没有流体物理含义，查看时应按球心与半径遮罩；截面不包含 Surfel 流体体积分数。诊断运行与纯推进效率计时分开执行。

已有 `center_y.vtk` 也可用标准库脚本直接生成真实粗细网格文件：

```sh
python3 Benchmarks/RefinedSphere3D/effective_plane_vtk.py center_y.vtk center_y_actual_grid.vtk
```

首轮 4 卡、80 粗步短程试算均正常结束：[三级球面剖分](re250_d48_sub3_pilot_20261203.json)的前处理／求解时间约 7.4／25.9 秒，[五级球面剖分](re250_d48_sub5_pilot_20261203.json)约 55.9／57.5 秒；五级剖分的 GPU Arena 已用峰值为每卡约 1.04～1.09 GB。两次终点仅 `t*=0.67`，载荷窗口尚处于起始瞬态，不作阻力或升力精度判据。

[五级剖分的几何统计](re250_d48_sub5_geometry_20261203.json)有 10,736 个切割格，其中 2,624 个流体体积分数低于 0.1，最小正值约 `9.06e-7`；固体体积与曲面面积分别为解析球的 99.853% 和 99.920%。这说明补丁层厚不能代替极薄切割格的数值验收。

## T33：V12 稀疏球壳短程试算

`T33_sparse_sphere.py` 使用已审核的[精确薄壳布局](sphere_shell_r5_8_layout.txt)。物理域为 `384×192×192`，L0 格宽为 2、网格为 `192×96×96`；L1／L2／L3 格宽依次为 1／0.5／0.25。球心 `(96,96,96)`、半径 6，默认五级球面剖分、`Re=250`。L3 名义上围绕球心半径 5～8 的区域，另保留 Surfel 与粗细界面所需的守护格；实际径向范围约 4.03～8.79。布局共 934 个互不相交的矩形盒，四层原始格数为 `1769472／81920／159296／132224`，扣除子层覆盖后共 2,096,232 个有效格。

布局文件首行是 `LBM3D_REFINEMENT_LAYOUT_V1`，第二行为层数和盒数，后续每行写 `level lo_x lo_y lo_z hi_x hi_y hi_z`；索引属于该层，`hi` 为不包含的上界。L0 盒必须与 AMReX 生成的基础分块一致，因此本案例设置 `amr.max_grid_size=32`、`amr.blocking_factor=2`。细层直接采用文件中的盒；L3 盒边最长为 56，不受 L0 的 `max_grid_size=32` 限制。更改布局后应重新核查嵌套、守护格和球面覆盖，不能只比较各层格数。

在有四张 CUDA 卡、系统 Open MPI 和已构建的三个程序的工作站上，从仓库根目录运行：

```sh
python3 Benchmarks/RefinedSphere3D/T33_sparse_sphere.py \
  /path/to/lbm3d_preprocess /path/to/lbm3d /path/to/new-run-directory \
  --package-contract /path/to/lbm3d_refinement_package_contract \
  --ranks 4 --steps 10 --export-center-plane
```

`--package-contract` 让 1／2／4 个 MPI rank 分布式重读 V12 包，比较四层宏观场的逐格四分量位哈希、每层有效流体记录数及固体体积。默认五级球面剖分还与[既有 D48 几何体积](re250_d48_sub5_geometry_20261203.json) `903.4470585808224` 对照；终态复合流体体积也须给出同一固体体积。`--gpu-devices` 可指定四个 GPU 编号，例如 `0,1,2,3`。脚本保存输入、布局、案例包、各阶段日志和 `result.json`；选择 `--export-center-plane` 时还生成可在 ParaView 用 `cell_width` 查看实际粗细单元的 `center_y_actual_grid.vtk`。

V13 使用 `--reflected-transport` 时，`--package-contract` 指向 `lbm3d_refinement_package_contract`，`--transport-package-contract` 指向 `lbm3d_reflected_transport_distributed_contract`。前者核对 1／2／4 rank 的四层初态、流体记录和固体体积，后者核对反射输运盒数、源列数、目标路由数及内容哈希，并在测试目标内部改变块到 rank 的映射再次读取。AA 结果的跨 rank 整场比较仍由 T34 完成。

V12 通过 `VisMF` 按层分布式写入和读取四分量初态，按实际 BoxArray 重建覆盖关系；L0～L2 只保存未被子层覆盖的流体体积／质心记录，L3 保存 Surfel 方向与支持。推荐块映射仅在 rank 数及硬件签名匹配时使用，否则由 AMReX 重新分配。本路径是静态 2:1 分层、固定球面、x 向入口／出口和 y／z 周期边界的结构与短程数值试算；10 个粗步不能用于 Re=250 阻力、升力或尾迹验收，也不提供三维全场或精确 Restart。

`T34_sparse_sphere_bits.py` 默认对已生成的四层或五层 V12／V13 包做 0／1／2／10 粗步、1／2／4 卡整场回归。它通过 FIFO 读取各层有效区的 19 个 AA 存储分量，逐层计算 SHA-256 并比较不同 rank 的结果，同时检查子层步数、流体体积、质量与每步载荷；四层 D48 约 163 MB 的单次字节流只逐次处理，不保存全场文件。可用 `--steps 0 1 2` 先完成短程门槛，随后用 `--steps 10` 补齐余下三组；两份结果共同覆盖默认矩阵。需要另行构建测试目标 `lbm3d_refined_surfel_contract`：

六层案例若只改变 Box 分块，T34 的原始字节流会随 FAB 顺序改变。`T52_layout_field_compare.py <contract> <case-A> <case-B> <output> --steps 0` 从各包 `InitialMacros*_H` 读取真实 BoxArray 顺序，按物理格点重排每层 19 个存储分量后比较覆盖与值；`--steps 10` 可继续核对短程演化。它是跨布局一致性检查，不能替代每个布局自己的 1／2／4 rank T34 门槛或长程物理验收。

```sh
python3 Benchmarks/RefinedSphere3D/T34_sparse_sphere_bits.py \
  /path/to/lbm3d_refined_surfel_contract \
  /path/to/T33-run-directory/inputs /path/to/new-T34-directory
```

加 `--no-loads` 可单独验证不收集载荷的生产路径：仍逐位比较整场分布函数并检查流体质量，日志应无逐步载荷行。

[2026-12-03 稀疏球壳优化记录](v12_sparse_optimization_20261203.json)采用同一 V12 包、10 步预热后的 50 步纯推进计时。未请求载荷时省去 Surfel 载荷归约，并把粗细界面的限制、半步填充及全步路由改为按本地盒批量发射。单卡从 4.807 降到 2.078 秒／粗步；最终二进制的 2／4 卡分别为 1.060／0.435 秒／粗步。V12、V11、V10 的短程整场分布函数仍与改动前逐位相同。该记录只说明结构、短程数值数据流和性能，不能替代 Re=250 物理验收。

## 实验性尾流与界面布局

运行 `python3 Benchmarks/RefinedSphere3D/generate_wake_layouts.py` 可从上述已审核薄壳布局确定性生成两个独立候选：[仅延长 L1](sphere_shell_wake_l1_layout.txt)和[同时延长 L1/L2](sphere_shell_wake_l1_l2_layout.txt)。两者都逐盒保留 L0 和球面附近的 L3；前者让 L1 覆盖到物理 `x=180`，后者再让 L2 覆盖到 `x=144`。生成器检查同层盒不重叠、子层 2:1 对齐及两父格边距。相对原布局，L1 增加 24,000 格，L1/L2 组合再增加 65,536 个 L2 格；按每粗步的层级子步次数粗算，格点推进工作量分别约增加 1.3% 和 8.6%，不含界面、Halo 与 IBM 开销。

这两个文件用于检查尾流布局的整体敏感性，尚未通过球体物理验收。先比较原布局与仅延长 L1 的结果，再比较两个尾迹候选。初始扰动位于球后方，更换布局也会改变扰动的网格采样，因此载荷差不能单独归因于粗细界面位置。`T33_sparse_sphere.py` 可通过 `--layout-file` 选择候选；`T34_sparse_sphere_bits.py` 使用 `--reviewed-layout` 核对对应候选及其整场逐位一致性。

[L3 下游窄管实验布局](sphere_shell_wake_l1_l2_l3_layout.txt)在 L1/L2 候选基础上，仅增加物理 `x=[104,112)`、`y/z=[90,102)` 的 L3 覆盖；原 L3 球壳及 L0～L2 完全保留，L3 增加 73,728 格。它用于检查最细层下游界面位置的敏感性，不是默认网格，也不能消除初始扰动采样的混杂影响。生成器同样验证每层盒不重叠、2:1 对齐和两父格边距；案例包、多卡逐位及短程物理诊断结果见下文筛查记录。

[L3 迎风窄管实验布局](sphere_shell_wake_l1_l2_l3_front_layout.txt)同样保留原 L3 球壳和 L0～L2，仅在物理 `x=[84,88)`、`y/z=[90,102)` 增加 36,864 个 L3 格。它把球体迎风侧的局部 L3 界面从 `x=88` 移到 `x=84`，用于检查 T36 迎风切割格速度是否受该界面位置影响；球面几何和 Surfel 支撑保持不变。该布局也只是敏感性试验，不能由载荷变化直接推断壁面公式误差；案例包、多卡逐位及短程物理诊断结果见下文筛查记录。

## T35：复用 V12／V13／V14 包的球体物理试算

`T35_re250_sparse.py` 只读取已完成的 V12／V13／V14 案例包和输入文件，不重新前处理或写出三维全场。`--reynolds` 可选 100／250／300，默认 250 以复现已有记录；脚本核对输入与包头中的来流速度、边界和物理域，并把实际包路径显式传给求解器。它运行指定粗步数，在 `loads.csv` 保存逐次采样的阻力和两个横向升力系数，在 `result.json` 保存后期窗口统计、流体质量、哈希和完成状态。可选 `--export-center-plane` 在终态生成具有真实粗细单元的 ParaView 中心截面；`--measure-step-time` 另跑 10 步预热、50 步计时，要求启用测试钩子的构建，并保持载荷收集路径但不在计时窗输出载荷。脚本的 `trial_complete` 只表示计算和诊断完整，不自动宣称物理验收；物理判据见 [P2-IBM 球体物理验收协议](ACCEPTANCE.md)。

```sh
python3 Benchmarks/RefinedSphere3D/T35_re250_sparse.py \
  /path/to/lbm3d /path/to/T33-run-directory/inputs /path/to/new-T35-directory \
  --ranks 4 --steps 1200 --load-interval 10 \
  --window-start-tstar 10
```

当前基准布局的粗层 `dt=2`、`U∞=0.1`、`D=12`，故 `t*=coarse_step/60`；上例只到 `t*=20`，用于观察演化，不能判定后期稳态。9000 个粗步对应 `t*=150`，V12 已完成这项长程试算，结果见下文。载荷采样会启用逐细步载荷归约，长程运行的时长应使用同样启用载荷的短窗计时估算，不能直接采用 `ibm.load_interval=0` 的性能数据。Re=250 的误差与敏感性门槛见 [验收协议](ACCEPTANCE.md)；域尺寸、粗细界面、网格和球面剖分尚未完成物理验收。

### Re=100／300 后期诊断

两项物理验收须先通过 [Re=250 主协议](ACCEPTANCE.md)，后续预定窗口和数值门槛见 [Re=100／300 验收口径](RE100_RE300_ACCEPTANCE.md)。

`T47_re100_regime.py` 先准备稀疏采样点，再与同一次 T35 的 Re=100 结果配对分析。轴向探针从球尾延伸超过 `1.5D`，每个轴向站点在横向四个相邻格心取值并双线性插值到轴线；末态采样由求解器按实际复合网格定位。分析时从案例包的静态 Surfel 体积记录识别切割／实体格；负到非负的候选零点只有在完整流体轴线格心连续顺流、至少延伸至球尾后 `1.5D` 时，才作为回流终点。六个环形探针组仅比较同层、同实际轴向位置及半径、四象限均有完整流体格的样本；缺少可比组时标为 `not_evaluable`，不把格心半径差造成的径向梯度误作轴对称误差。`prepare` 和 `analyze` 对包头、布局、输入、采样文件及全部静态 Surfel 文件的摘要进行核对。T35 必须显式选择从 `t*>0` 开始且截至最终时刻的后期窗口。

```sh
python3 Benchmarks/RefinedSphere3D/T47_re100_regime.py prepare \
  /path/to/case/inputs /path/to/re100_points.csv /path/to/re100_probe.json
python3 Benchmarks/RefinedSphere3D/T35_re250_sparse.py \
  /path/to/lbm3d /path/to/case/inputs /path/to/new-re100-run \
  --reynolds 100 --ranks 4 --steps N --load-interval K \
  --window-start-tstar T --sample-points-input /path/to/re100_points.csv
python3 Benchmarks/RefinedSphere3D/T47_re100_regime.py analyze \
  /path/to/re100_probe.json /path/to/new-re100-run/result.json \
  /path/to/new-re100-run/sample_points_output.csv /path/to/re100_diagnostic.json
```

`T48_re300_periodic.py` 读取 T35 的 Re=300 `loads.csv`，对后期窗口中去均值的 `(C_{L,y},C_{L,z})` 求二维主成分，以有符号投影的上穿零点定义完整周期和 `St`；平均升力向量、主振荡轴、两轴标准差、逐周期振幅和周期漂移分别报告。若平均升力轴与主振荡轴的绝对点积小于 `0.999`，主振荡振幅仍报告，但对文献升力振幅的相对差置空并标记不可比；该数值仅是临时诊断可比性约定，不是物理放行门槛。窗口必须以运行终态结束、至少有五个完整周期；最大采样间距必须让参考周期和每个实测周期都至少有 20 个采样间隔，避免混叠。下例的 `N`、`T`、`K` 应在运行前根据预计后期窗口和采样密度设定；脚本不会自动挑选有利窗口。

```sh
python3 Benchmarks/RefinedSphere3D/T35_re250_sparse.py \
  /path/to/lbm3d /path/to/case/inputs /path/to/new-re300-run \
  --reynolds 300 --ranks 4 --steps N --load-interval K \
  --window-start-tstar T
python3 Benchmarks/RefinedSphere3D/T48_re300_periodic.py \
  /path/to/new-re300-run/result.json /path/to/re300_diagnostic.json
```

完成 T47 或 T48 后，用 `T53_re100_re300_fixed_gates.py` 对照已冻结的
[Re=100／300 验收口径](RE100_RE300_ACCEPTANCE.md)计算可自动判定的标量门槛，
并核对诊断文件对应同一次 T35 运行：

```sh
python3 Benchmarks/RefinedSphere3D/T53_re100_re300_fixed_gates.py \
  100 /path/to/new-re100-run/result.json /path/to/re100_diagnostic.json \
  /path/to/re100_fixed_gates.json
python3 Benchmarks/RefinedSphere3D/T53_re100_re300_fixed_gates.py \
  300 /path/to/new-re300-run/result.json /path/to/re300_diagnostic.json \
  /path/to/re300_fixed_gates.json
```

三档网格完成后，用 `T54_re100_re300_grid.py` 核对实际 L1～L5 物理补丁、同一求解器二进制、后期稳定性，以及 D144／D192 的原始量差异。输入 JSON 的 `reynolds` 为 `100` 或 `300`，`grids` 含 `D96`、`D144`、`D192` 三项，每项给出已完成的 `case` 目录、`t35` 结果和 `diagnostic`（T47 或 T48）路径。例如：

```sh
python3 Benchmarks/RefinedSphere3D/T54_re100_re300_grid.py \
  /path/to/re100_grid_suite.json /path/to/re100_grid_result.json
```

两项输出的 `diagnostic_complete` 只表示数据足以计算指标；`full_p2_ibm_acceptance=not_assessed`。Re=100 稳态／轴对称性和 Re=300 周期平稳性仍需结合所报告的半窗差、环形偏差、PCA 次轴方差与振幅漂移审查，并完成协议中的网格、球面、界面和外边界敏感性。案例包当前不保存原始 `sphere.radius`、球心和前处理输入摘要；若前处理后改动这些输入，现有包头校验不能证明标称直径与静态球面一致，物理验收必须使用保留原始输入的案例包。

`T37_re250_load_plot.py` 将 T35 的 `loads.csv` 绘为阻力系数及横向升力模长随 `t*` 的诊断曲线；参考线由命令行显式给出，短程曲线不作为物理验收：

```sh
python3 Benchmarks/RefinedSphere3D/T37_re250_load_plot.py \
  /path/to/T35-run-directory/loads.csv /path/to/loads.png \
  --output-pdf /path/to/loads.pdf \
  --reference-cd 0.701 --reference-cl 0.059 \
  --window-start-tstar 100 --window-end-tstar 150
```

[2026-12-03 P2-IBM 短程筛查记录](v12_p2_re250_screen_20261203.json)保存两个尾流候选的 0／1／2／10 粗步、1／2／4 卡整场逐位门槛，以及原薄壳与延长 L1/L2 布局在 `t*=3–5` 的 Re=250 载荷与迎风面近壁速度分组。后者的平均 `C_D` 分别为 0.79472 和 0.79357，薄切割格反向切向速度的数量几乎不变。该窗口仍处于启动瞬态；更换布局也改变初始扰动在网格上的采样，不能单凭该差值判断界面误差或物理精度。记录还给出含载荷收集时的四卡纯推进对照，以及拷至 Mac 的真实分层中心截面 VTK 路径。
延长 L1/L2 的试算另推进至 `t*=20`，`t*=15–20` 的平均 `C_D=0.72806`、横向载荷模长 `0.03820`；近壁反向速度仍在，流场仍处演化阶段，中心截面 VTK 和完整诊断见同一记录。
同一 V12 冻结源码的四卡长程试算已推进至 `t*=150`：[完整验收记录](v12_re250_t150_long_run_20261203.json)包含重跑命令、哈希和各项门槛。`t*=100–150` 的平均 `C_D=0.72767`，与参考值相差 3.80%，通过 5% 门槛；平均升力向量模长 `C_L=0.05094`，偏低 13.66%，未过 10% 门槛。迎风附着区 `α≥0.01` 的负切向速度占流体体积 10.41%，未过 1% 门槛。该次运行完成但 **Re=250 物理验收未通过**；网格、球面、界面和外边界敏感性仍待实施。终态实际分层中心截面 VTK 已导出至本机，路径和校验值见记录。

仅向下游延长 L3 的候选通过了案例包及 0／1／2／10 粗步 × 1／2／4 卡逐位门槛；其 `t*=3–5` 平均 `C_D=0.79370`，对照原 L3 布局的 `0.79357`，迎风面近壁分组几乎不变，因此该短程试验不构成物理放行。
仅向上游延长 L3 的候选也通过同一逐位门槛，`t*=3–5` 平均 `C_D=0.79418`；在两种布局的同一 1,704 个迎风切割格中，728 格的切向速度为负，占这些格的流体体积约 9.05%，说明只移动 x 向前界面尚未消除这一近壁现象。

## V13：反射目标输运候选

V13 在 V12 稀疏球壳上增加固定凸体的反射目标输运计划；前处理按块保存源支撑分区、目标行和梯度系数，求解器在 GPU 上使用碰撞后物理分布函数生成反射贡献与载荷，并写回 AA 目标槽。`T33_sparse_sphere.py --reflected-transport` 选择这一路线；不加此选项仍生成历史 V12 包。T34／T35／T36 根据包头读取 V12 或 V13，现有 V12 记录不因加入 V13 而改变。

`T58_fluid_routing.py /path/to/lbm3d_preprocess` 使用临时四层小球稀疏包，以 1／2／4 个 MPI rank 写入并逐字节比较 Surfel 与反射输运静态记录；另用单个 L0 块的布局检查 1／4 rank 下仍以布局文件定义块、只重新分配 rank。它不代替 T34 的求解器整场逐位门槛或球体物理验收。

`T60_preprocess_multinode.py` 记录前处理的完整壁钟时间、逐 rank 峰值主机内存、同节点各 rank 峰值 RSS 之和与实际主机分布，并在计算前检查共享输出目录与所需主机数。运行方法见[前处理说明](../../Source/Preprocess/README.md)；T60 不判断球体物理精度。

[D48／D96 前处理 rank 对照](v13_preprocess_d48_d96_rank_scaling_20261206.json)使用同一 CPU 二进制与单节点 28 个物理核心，分别比较 1×28、2×14、4×7 rank×OpenMP 线程布局；每档两次完整案例包写入。该对照固定总 CPU 核心数，反映 MPI/OpenMP 分解对完整前处理时间的影响，不是增加计算资源的强扩展效率。

[D48／D96 单线程 rank 对照](v13_preprocess_d48_d96_omp1_rank_scaling_20261206.json)保持每 rank 一个 OpenMP 线程，比较 1／2／4 rank 各一次完整包写入；总 CPU 核心数随 rank 数增加，可计算 2／4 rank 的强扩展效率。两组测量均来自当时未归档精确 diff 的工作树，二进制也分别构建；结果用于探索 rank 布局，不作为可严格复现的发布性能基线。

[V13 小球逐位记录](v13_small_aa_bitwise_20261203.json)覆盖 32³ 粗层、四层各 32³ 格、半径 0.75 的开发案例：0／1／2／10 粗步 × 1／2／4 rank 共 12 次，四层有效区全部 19 个 FP32 AA 存储分量在相同步数的不同 rank 数下具有相同的整场 SHA-256。D48 基准球壳的 V13 包已生成，几何闭合容差的扫描依据见[记录](v13_d48_geometry_tolerance_20261203.json)；关闭载荷诊断时，0／1／2／10 粗步 × 1／2／4 rank 的整场逐位比较也已[通过](v13_d48_aa_bitwise_noloads_20261203.json)。启用载荷的账本在第 3 粗步出现可重复的质量残差，详见[定位记录](v13_d48_ledger_probe_20261203.json)。这些均是层间时序修复前的定位资料。

[FP64 界面通量诊断](v13_d48_interface_flux_diagnostic_20261204.json)显示 L3 单步原始质量、界面进出通量和 IBM 实际写回的残差小于 `1e-12`，L2 壳层总质量残差在 IBM 扰动后高于无 IBM 控制组。将 L3 外界面移远的三粗步对照使复合流体质量变化缩小约 465 倍，但原始复合质量和壳层残差仍变化；外边界质量项远小于该残差。这些修复前短诊断帮助定位了 `FillFineHalfStep` 中过早使用 `first(s)` 的层间时序错误，不能代替修复版长程验收。

V13 球体按[球体物理验收协议](ACCEPTANCE.md)先完成 Re=250 的账本、长程载荷和各项敏感性；通过后再分别验收 Re=100 和 Re=300。D32／D64 和域尺寸生成器可加 `--reflected-transport` 生成 V13 输入，但生成布局不等于该工况已通过 GPU 包、逐位或物理门槛。

以下是修复层间 `half-step reentry` 时序之前的历史诊断，不作为修复版的网格收敛或物理验收数据：[V13 D48 的 `t*=150` 长程记录](v13_d48_t150_trial_20261204.json)在固定后期窗口得到 `C_D=0.71649`（相对参考 +2.21%）和 `C_L=0.04665`（−20.94%）；两个半窗的均值差很小。[同期近壁诊断](v13_d48_t150_nearwall_20261204.json)中 `α≥0.01` 的 3936 个迎风切割格没有负切向速度。

修复版默认混合精度 D48 的[带载荷短程逐位记录](v13_d48_reentry_fixed_aa_bitwise_20261204.json)已通过 0／1／2／10 粗步 × 1／2／4 rank 的 12 次运行，19 个存储分量在相同步数下整场逐位一致；最大质量账本残差为 `0.00596662`，低于该门槛约 `0.01415`。[修复版 `t*=150` 长程记录](v13_d48_reentry_fixed_t150_trial_20261204.json)在固定后期窗口 `t*=100–150` 得到 `C_D=0.7127795373`（相对参考 +1.680%）和 `C_L=0.0561947990`（−4.755%）；[同期近壁诊断](v13_d48_reentry_fixed_t150_nearwall_20261204.json)的 3936 个迎风切割格负切向速度流体体积为零。这些 D48 载荷、近壁和短程门槛均通过；网格、球面剖分、粗细界面和域边界敏感性尚未完成，因此 P2-IBM 的 Re=250 物理验收仍未放行。

[修复版 D48 外层界面 A／B 对照](v13_d48_outer_interface_ab_reentry_fixed_t150_20261204.json)在同一 `t*=100–150` 窗口得到：移动 L3 外层界面后，`C_D` 相对 A 变化 −0.24%，通过 1% 门槛；`C_L` 变化 +8.88%，超过 3% 门槛。A／B 的 3936 个迎风切割格均无负切向速度，B 的[长程载荷](v13_d48_outer_interface_b_reentry_fixed_t150_trial_20261204.json)和[近壁记录](v13_d48_outer_interface_b_reentry_fixed_t150_nearwall_20261204.json)已保存。原始载荷接近 DNS 并不表示界面敏感性已通过；改变补丁时初始扰动的离散采样也可能变化，须继续分离来源并复测。B 的实际分层中心截面 VTK 路径及 SHA-256 在对照记录中。

`T38_l4_surface_shell.py` 在原 D48 稀疏布局内增加球面 L4 薄壳，使球径由 48 个 L3 格提高到 96 个 L4 格。初始 `--support-band 0.375` 宽壳的 L4 有 481,792 格，仅用于生成完整静态 Surfel 支撑快照；该次前处理未写出 `Complete`，不能作为求解案例包。从快照提取实际切割格和源支撑、再向内外留两格三维守护带，得到 4 格对齐薄壳：L4 有 389,632 格、637 个盒，L3 补 768 格，L3 原有球内空洞保留。2,054 条采样射线的最小内／外厚度为 3／3.75 个 L4 格；盒对齐后局部最远格心延伸到球面内／外 9.21／10.35 格，因此“两格”指真实支撑之外的守护带，不是整圈壳层恰好两格。最终[五层布局](sphere_surface_l4_thin_layout.txt)已作为 43 KB 文本固定入库，SHA-256 为 `1788baafebd427e4a68e03700e98b6915ff157aabee3cfa9f3068f325c35ae1d`；重新生成案例不依赖那份失败快照。冻结布局能重建相同几何，但新案例目录会改变 `inputs` 中的绝对包路径及其 SHA；必须重新前处理和验证，不能把旧包的逐位记录直接视为新路径的重跑证据。生成器的中心截面 VTK 只显示网格层级，不是计算流场。五层案例包、逐位测试及物理结果须分别完成后才记为通过。

在 GPU 工作站生成 L4 输入，使包和布局的绝对路径指向工作站。以下命令依次生成案例、前处理、检查 0／1／2／10 粗步 × 1／2／4 rank 的整场逐位一致性、准备近壁采样、计算至 `t*=20` 并导出真实分层流场截面：

```sh
python3 Benchmarks/RefinedSphere3D/T38_l4_surface_shell.py /path/to/l4-case \
  --frozen-layout
LBM_GPU_MAP=0,1,2,3 mpirun -np 4 python3 Benchmarks/TGV3D/rank_gpu.py \
  /path/to/lbm3d_preprocess /path/to/l4-case/inputs
python3 Benchmarks/RefinedSphere3D/T39_l4_package_support.py \
  /path/to/l4-case/package /path/to/l4-case/refinement_layout.txt \
  /path/to/l4-support-report.json --block-edge 4
python3 Benchmarks/RefinedSphere3D/T34_sparse_sphere_bits.py \
  /path/to/lbm3d_refined_surfel_contract /path/to/l4-case/inputs \
  /path/to/l4-bitwise-run \
  --reviewed-layout /path/to/l4-case/refinement_layout.txt
python3 Benchmarks/RefinedSphere3D/T36_near_wall.py prepare \
  /path/to/l4-case/package /path/to/l4-points.csv /path/to/l4-nearwall.json \
  --cell-width 0.125
python3 Benchmarks/RefinedSphere3D/T35_re250_sparse.py \
  /path/to/lbm3d /path/to/l4-case/inputs /path/to/l4-t20-run \
  --steps 1200 --ranks 4 --load-interval 10 --metrics-interval 60 \
  --window-start-tstar 15 --sample-points-input /path/to/l4-points.csv \
  --export-center-plane
python3 Benchmarks/RefinedSphere3D/T36_near_wall.py analyze \
  /path/to/l4-nearwall.json /path/to/l4-t20-run/result.json \
  /path/to/l4-t20-run/sample_points_output.csv \
  /path/to/l4-nearwall-summary.json
```

本轮原始薄布局来自一次失败前处理留下的静态快照；其包未写出 `Complete`。复核该次生成包的来源时，可给 `T39` 追加 `--source-snapshot /path/to/l4-surfel-snapshot/package`，同时比较源与最终包的切格和支撑集合。常规复现使用上述冻结布局，`T39` 检查最终包的 L4 有效区与两格守护带覆盖源、目标、AA 槽和切割格；两种检查均不证明 Surfel 法向、体积和力臂逐位相同，也不代替物理验收。本轮五层包已写出 `Complete`，[T39 支撑审计](v13_d96_l4_support_verified_20261204.json)通过：L4 389,632 格、637 盒，L0～L3 有效切格为零，源快照与最终包的切格、守护中心集合相同；[1／2／4 rank 包合同](v13_d96_l4_package_contracts_20261204.json)也通过。[只读目标行复核](v13_d96_l4_target_row_residuals_20261204.json)覆盖 3,361,080 行，没有超出有界容差的行；流体体积分数至少 0.01 的目标行最大相对残差为 `8.22e-12`，最薄的 864 行最大相对残差为 `1.89e-4`。这只是静态体积账本，不是流场精度证明。L4 带载荷短程逐位门槛由 [0／1／2 步记录](v13_d96_l4_aa_bitwise_012_20261204.json)和[10 步记录](v13_d96_l4_aa_bitwise_10_20261204.json)共同覆盖 12 次运行；同一步数下，1／2／4 rank 的五层有效区 19 个存储分量整场 SHA 一致，最大质量账本残差 `0.00596651`。长程载荷和物理精度仍待验收。`T35 --export-center-plane` 生成含宏观场的 `center_y_actual_grid.vtk`；生成器的 `surface_shell_center_y.vtk` 仅含网格。

[L4 `t*=1` 四卡短程记录](v13_d96_l4_t1_trial_20261204.json)完成 60 个粗步并输出真实分层中心截面；前 10 步预热、后 50 步纯推进的含载荷耗时为 `2.0114 s/粗步`。按这一早期短窗估算，`t*=20` 的 1200 步约需 40.2 分钟、`t*=150` 的 9000 步约需 5.03 小时，均未计入启动、文件 I/O 和后期变化，因此长程用时须实测。AMReX GPU arena 报告的四卡已用峰值范围为 622～657 MB，不能当作整卡总显存占用。`t*=1` 尚在启动过渡期，其载荷不用于 Re=250 的后期物理判定。

[L4 `t*=20` 四卡试算](v13_d96_l4_t20_trial_20261204.json)完成 1200 个粗步，实际求解墙时约 41.9 分钟；固定 `t*=15–20` 窗口的 `C_D=0.7120637872`、平均横向升力向量模 `C_L=0.0438686522`，`C_{L,y}` 两半窗均值差约 `−0.00533`，说明横向载荷仍在演化。[T36 近壁检查](v13_d96_l4_t20_nearwall_20261204.json)覆盖 L4 球面迎风区 15,768 个切割格，所有流体体积分数组的负切向速度格数及体积均为零。该短窗不用于 `t*=100–150` 的后期载荷或网格收敛验收。[本机真实分层中心截面 VTK](/Users/hanbo/Downloads/LBM3D_Re250_V13_D96_L4_tstar20_center_y_actual_grid.vtk) 的 SHA-256 为 `c0c43d408797637356b08e4c4b5e68878e66c9c9166bc39948e9635bf83c5626`，含 29,196 个截面单元，其中 L4 为 3,392 个；球内固体格的场值不代表物理流场。用 `T37_re250_load_plot.py` 绘制的 [本机短程载荷图](/Users/hanbo/Downloads/LBM3D_Re250_V13_D96_L4_tstar20_loads_diagnostic.png)（SHA-256 `ce182ed2a2c70ca74f863a9cf0418ded3af53e67b94ba6b90a0ec0f97faa9bc7`）展示瞬时 `C_D` 和横向升力模；图中参考线仅供观察，横向升力物理门槛使用后期平均向量的模。

## T36：球面切割格近壁速度诊断

`T36_near_wall.py` 读取 V12 或 V13 包最细层 L3 或 L4 的 `Surfels/Box_*` 流体体积和质心，选择球体迎风面 `-0.9 ≤ n_x ≤ -0.2` 的切割格，按流体体积分数分组，单列小于 `10⁻⁴`、`10⁻³` 和 `10⁻²` 的极薄切割格。`prepare` 为每个切割格生成一个格心采样点，并尽可能沿向外法向寻找一个完整流体格作参照；`analyze` 读取终态 `sample_points_output.csv`，报告切向速度反向的格数比例和流体体积比例、体积加权平均 `u_t/U∞`、最小 `u_t/U∞`，以及外侧参照为正时的配对反向比例。实际求解器读取的是格点宏观量，质心用于选取近壁格和确定切向方向，不执行质心插值。此诊断不自动判定 Re=250 物理验收。

```sh
python3 Benchmarks/RefinedSphere3D/T36_near_wall.py prepare \
  /path/to/V12-package points.csv near_wall_metadata.json
python3 Benchmarks/RefinedSphere3D/T35_re250_sparse.py \
  /path/to/lbm3d /path/to/T33-run-directory/inputs /path/to/T35-run-directory \
  --steps 1200 --sample-points-input /absolute/path/to/points.csv
python3 Benchmarks/RefinedSphere3D/T36_near_wall.py analyze \
  near_wall_metadata.json /path/to/T35-run-directory/result.json \
  /path/to/T35-run-directory/sample_points_output.csv \
  near_wall_summary.json
```

默认球心 `(96,96,96)`、计算域起点 `(0,0,0)`、半径 6、L3 格宽 0.25、来流速度 0.1；L4 案例须指定 `--cell-width 0.125`。若案例改变，`prepare` 的 `--center`、`--prob-lo`、`--radius`、`--cell-width` 和 `--speed` 必须与案例一致。`prepare` 从包旁的 `inputs` 读取对应布局，记录两者的 SHA-256。`analyze` 要求 T35 的运行状态为 `trial_complete`，并核对案例输入、布局、包头、采样输入及采样输出的 SHA-256；旧 metadata 缺少新增哈希时须用原包和相同参数重新 `prepare`。摘要记录这些哈希与 T35 结果文件的哈希，以便回溯。该状态不表示物理验收通过。

若只看更靠迎风正面的最细层切割格，可在 `analyze` 命令后加 `--normal-x-max -0.6`；它复用完整采样文件，仍校验所有点，但摘要只统计 `-0.9 ≤ n_x ≤ -0.6` 的格点，并记录筛选后的格数。

## T40：Re=250 固定阈值判定

`T40_re250_fixed_gates.py` 读取 T35 完成记录和同次 T36 近壁摘要，先核对结果文件、包头及已记录的输入／布局 SHA-256，再按[预先冻结的协议](ACCEPTANCE.md)检查 `t*=100–150`，或未达稳态后延长 `50D/U∞` 所用的 `150–200` 末段窗口。所选窗口必须在实际运行终点结束，允许浮点时间的小量舍入。两个窗口各分为两半，判据均为阻力相对差 ≤0.5%、横向升力平均向量差 ≤0.002、原始 `C_D` 相对参考 ≤5%、原始 `C_L` 相对参考 ≤10%，以及 `α≥0.01` 迎风切割格的负切向速度流体体积占比 <1%。T36 现单独输出精确的 `alpha_ge_001` 汇总；旧摘要没有这项时，T40 将该判据标为未判，需用原采样文件重新运行 T36 `analyze`。其他时间窗口或运行终点与所选窗口末端不同的结果标为未判。输出 JSON 写明每项通过、失败或未判，失败或未完成时命令返回非零。

```sh
python3 Benchmarks/RefinedSphere3D/T40_re250_fixed_gates.py \
  /path/to/T35-run/result.json /path/to/T36-nearwall.json \
  /path/to/T40-fixed-gates.json
```

T40 只判断上述可由两份摘要直接证明的项目。持续周期振荡、跨网格成片逆向速度、极薄格稳定性、三档网格、球面剖分、粗细界面及外边界敏感性仍须分别检查；即使 T40 输出 `automatic_subset_passed`，也不代表 P2-IBM 物理验收完成。

`T50_near_wall_patches.py` 复用同次 T36 metadata、T35 完成记录和末态采样，识别 `α≥0.01` 且切向速度低于 `−0.01U∞` 的最细层切割格。它按 26 邻接列出连通区，给出格数、流体体积和以球径归一的空间范围，供相邻分辨率检查逆流斑是否持续存在；孤立格单独计数。脚本核对 T35 的输入及采样摘要，但输出仍是诊断，不自行判断跨网格物理验收。

```sh
python3 Benchmarks/RefinedSphere3D/T50_near_wall_patches.py \
  near_wall_metadata.json /path/to/T35-run/result.json \
  /path/to/T35-run/sample_points_output.csv /path/to/T50-patches.json
```

## 域尺寸敏感性案例准备

`generate_domain_sensitivity_cases.py` 从已审核的 L1/L2 尾流布局生成三个单因素候选：把入口从球心前方 8D 移到 13.33D、把出口从后方 24D 移到 29.33D，或把横向周期宽度从 16D 增到 21.33D。球径、Re、来流速度、初始扰动、球面剖分和最细格宽保持不变；脚本校验四层盒的 2:1 对齐、互不重叠与两父格边距。它只写布局、输入和哈希清单，不运行前处理或求解。请在 GPU 工作站上生成，使输入中的绝对路径指向工作站文件：

```sh
python3 Benchmarks/RefinedSphere3D/generate_domain_sensitivity_cases.py \
  /path/to/new-domain-cases
LBM_GPU_MAP=0,1,2,3 mpirun -np 4 python3 Benchmarks/TGV3D/rank_gpu.py \
  /path/to/lbm3d_preprocess \
  /path/to/new-domain-cases/upstream_plus_64/inputs
python3 Benchmarks/RefinedSphere3D/T34_sparse_sphere_bits.py \
  /path/to/lbm3d_refined_surfel_contract \
  /path/to/new-domain-cases/upstream_plus_64/inputs \
  /path/to/new-upstream-bitwise-run \
  --case-manifest /path/to/new-domain-cases/upstream_plus_64/manifest.json
python3 Benchmarks/RefinedSphere3D/T35_re250_sparse.py \
  /path/to/lbm3d \
  /path/to/new-domain-cases/upstream_plus_64/inputs \
  /path/to/new-upstream-long-run \
  --steps 9000 --ranks 4 --load-interval 10 \
  --window-start-tstar 100 --export-center-plane
```

其余两个候选目录名为 `downstream_plus_64` 和 `lateral_period_256`。入口移到负坐标后，`T36_near_wall.py prepare` 须传入 `--prob-lo -64 0 0`；横向扩大后须传入 `--center 96 128 128`。`T34_sparse_sphere_bits.py --case-manifest` 会核对输入和布局哈希、几何设置与动态域体积，再执行 0／1／2／10 步 × 1／2／4 卡整场逐位门槛。当前三个候选尚未经过 CPU 前处理、短程逐位或长程物理试验。

## 网格敏感性案例准备

`generate_grid_sensitivity_cases.py` 保持四层、物理域 `384×192×192`、球径 12、`U∞=0.1`、球面剖分五级及物理缓冲层宽度 24，生成最细球径 D32 和 D64 两档；现有 L1/L2 尾流案例为 D48 中档。L0 格宽依次为 3、2、1.5，球面最细格宽为 0.375、0.25、0.1875。生成器将细层盒边界映射到相邻偶数索引，并仅补足必需的两父格守护区；因此各档补丁的物理边界接近但不逐点相同，最细层盒边界相对 D48 的最大偏移分别为 0.25 和 0.125。界面位置须另做敏感性试验。

```sh
python3 Benchmarks/RefinedSphere3D/generate_grid_sensitivity_cases.py \
  /path/to/new-grid-cases
```

请在 GPU 工作站生成并使用 `D32/inputs`、`D64/inputs` 分别运行前处理、`T34_sparse_sphere_bits.py --case-manifest` 和 `T35_re250_sparse.py`，命令形式与上面的域尺寸案例相同；`T36_near_wall.py prepare` 对两档须分别指定 `--cell-width 0.375`、`--cell-width 0.1875`。生成器只完成 CPU 布局与解析球面的一格邻域覆盖检查，尚未通过 GPU 案例包、Surfel 支撑、1／2／4 卡逐位或长程物理门槛。

## T42：六层 L5 球面候选网格

`T42_l5_surface_shell.py` 以冻结的 D96/L4 布局为父层，保持物理域、球心、半径和五级球面剖分不变，再增加格宽 `0.0625` 的 L5。脚本按与前处理相同的 8192 个球面三角形确定相交体素；从这些体素向各坐标方向覆盖最多三格 Surfel／反射输运／AA 写入依赖，再增加两格缓冲，按块对齐，并递归补齐父层两格守护区。输出 `refinement_layout.txt`、可直接用于前处理的 `inputs`、`manifest.json` 和仅显示 L3–L5 有效网格的 `surface_shell_center_y.vtk`。该 VTK 没有流场变量。

```sh
python3 Benchmarks/RefinedSphere3D/T42_l5_surface_shell.py \
  /path/to/new-d96-l5-static-candidate
python3 -m unittest discover -s Benchmarks/RefinedSphere3D \
  -p test_l5_static_layout.py
```

默认四格块候选有 L5 `2,441,216` 格、`3,602` 个盒，六层合计每粗步约 `89,841,536` 次加权格点更新；2054 条射线测得球面向内／外的最小连续厚度为 `6.5／6.0` 个 L5 格，最大为 `14.75／15.0` 格，球内按 L5 格中心计数的 `70.21%` 没有被 L5 覆盖。可用 `--block-edge 2` 生成对照：L5 为 `2,085,888` 格、`13,336` 个盒、约 `78,471,040` 次加权更新，球内未细化比例 `74.03%`。两格缓冲是实际 IBM／AA 支撑以外的最小要求；网格块对齐使实际壳厚更大。四格块候选盒数少，优先用于首次 V13 包验证。

保持相同的 38,144 个四格基块，仅用 `--max-box-edge 64` 重新合并，可将 L5 盒数降至 2,472，格点覆盖和加权更新量不变；默认最大边长仍为 32，以保持现有布局哈希。64 格盒只是静态分块候选，尚未经过案例包或 GPU 性能对照。

`manifest.json` 的状态为 `static_candidate_only`。生成器的几何覆盖和父层守护区静态检查不能代替完成包中的 Surfel、源格、目标格、偶步 AA 槽及梯度邻格检查；这些由 `T41_l5_package_support.py` 在前处理完成后核对。完成包、短程 1／2／4 卡整场一致性和物理载荷验收仍需分别执行。新增 L5 后每粗步加权更新量约为既有 L4 的 `8.83` 倍，因此长程用时须先实测短程吞吐再估算。

`T44_compact_support_shell.py` 可在 **T42 宽壳的 V13 案例包写出 `Complete` 之后**，读取实际切割格、Surfel 支撑、正体积源、直接／反射目标、偶步 AA 槽及梯度邻格。默认 `all_support_buffer` 对每个实际支撑格再缓冲两格；可选 `solver_contract` 仅保留所有必须有效的细格，并只对 C++ `CasePackage` 要求的 Surfel cell 与 support source 做完整三维两格守护。后者更贴近薄壳目标，但**不是球面径向内外总共两格**。两种模式均四格块对齐、递归补齐父层两格，并由清单中的 `coverage_mode` 区分。它只接受固定的 D96 几何、Re=250 验收使用的入口速度 0.1、周期面、出口密度、sponge 和初始扰动设置，并核对包头边界值；黏度由求解器运行输入确定。默认最大盒边 32；`--max-box-edge 64` 仅供静态布局比较。清单保存各层 Surfel 和最细层反射输运记录的文件数及有序聚合 SHA-256，不对初态文件哈希。输出含 `inputs`、`refinement_layout.txt`、`manifest.json` 和**只有网格、没有流场**的中心截面 VTK。

可选 `--retile-parents --max-box-edge 64` 把 L0～L4 的相邻矩形块重新合并，同时把输入中的 `amr.max_grid_size` 改为 64。该操作保持每层有效格点集合不变。B64 重分块候选已通过完成包、T41、T34 的 0／1／2／10 步跨 rank 检查，以及 B32／B64 的 0 和 10 步逐物理格 19 分量对照，证据见[候选记录](v13_d96_l5_retile_candidate_20261204.json)；尚未完成纯单步性能或长程物理对照，不能替换当前 B32 基线。T34 的原始字节流按盒顺序写出，跨布局的总 SHA-256 不能直接比较；跨布局对照由 `T52_layout_field_compare.py` 按案例包盒顺序还原为物理格顺序后比较。

薄壳候选命令如下：

```bash
python3 Benchmarks/RefinedSphere3D/T44_compact_support_shell.py \
  /path/to/completed-v13-l5/package /path/to/compact-l5-candidate \
  --coverage-mode solver_contract
```

新布局仍须重新前处理，先用 `T41_l5_package_support.py --block-edge 4 --coverage-mode solver_contract` 审计**新完成包**，再用 `T34_sparse_sphere_bits.py --reviewed-layout /path/to/compact-l5-candidate/refinement_layout.txt` 做 1／2／4 卡短程逐位检查，最后作 Re=250 长程物理验收。T41 默认仍采用更强的 `all_support_buffer` 审计，审计报告同时列出两种模式所需的块数；T34 不加 `--reviewed-layout` 会默认核对旧四层布局；T44 的清单不是 T34 `--case-manifest` 所需的敏感性案例 schema。已完成 L4 包上的纯 CPU 算法试验：`solver_contract` 重现冻结布局的 389,632 格、637 盒及 SHA-256 `1788baafebd427e4a68e03700e98b6915ff157aabee3cfa9f3068f325c35ae1d`；强缓冲模式为 463,360 格、649 盒。L5 的两种候选尚待完成宽包后比较，不能从 L4 直接外推，也不能把静态壳层通过写成物理验收。

## L5 单因素敏感性案例准备

`generate_l5_sensitivity_cases.py` 接受 T42 的 SAT 宽壳或 T44 的实际支撑薄壳候选，保留其 `coverage_mode` 和 32／64 格最大盒边记录。它生成七个仅含布局、输入与哈希清单的单因素变体：`l3_upstream`、`l3_downstream`、`upstream_plus_64`、`downstream_plus_64`、`lateral_period_256`、`outlet_sponge_6`、`sphere_subdivisions_6`。前两个分别只扩展 L3 局部前、后界面；接下来的三个分别延长入口距离、出口距离或以球心为中心把 y/z 周期宽度从 192 增至 256。`outlet_sponge_6` 保持入口缓冲 12 个 L0 格，仅将出口改为 6 格，要求写出 V14 包；`sphere_subdivisions_6` 仅将球面八面体剖分由 5 次改为 6 次，保持网格盒原样。所有变体维持 Re=250 的球心、球径、速度和解析初始扰动公式。脚本检查盒不重叠、父层守护、L5 球面采样覆盖、输入单因素及哈希；球面剖分变体还须由新完成包确认更细三角面未越过细层有效区。新增 L3 管段和扩大域会增加初始场采样点，前处理后应在相同物理格心对照四分量初态，并核对新增点的解析扰动公式。

```sh
python3 Benchmarks/RefinedSphere3D/generate_l5_sensitivity_cases.py \
  /path/to/reviewed-l5-candidate /path/to/l5-sensitivity-cases
LBM3D_L5_STATIC_BASELINE=/path/to/reviewed-l5-candidate \
  python3 -m unittest Benchmarks/RefinedSphere3D/test_l5_sensitivity_cases.py
```

各目录 `manifest.json` 状态为 `prepared_not_run`；它们还须分别完成分布式前处理、按清单 `coverage_mode` 运行 T41、1／2／4 卡整场逐位检查和 Re=250 后期载荷比较。球面剖分若使固定薄壳无法容纳新支撑，必须建立两次剖分共用的加宽布局再重跑两包，不能把网格改变混入剖分敏感性结论。

### T45：三档固定物理补丁静态案例

[验收协议](ACCEPTANCE.md)要求三档网格的各层补丁在物理空间一致。`T45_three_grid_static.py` 从**已有 `Complete` 和 `T41 --coverage-mode solver_contract` 通过记录的 B 案例**取得 L1–L4 母布局；冻结的 [L4 球面薄壳](sphere_surface_l4_thin_layout.txt)作为三档共用的 L5 物理壳层。它独立生成最细球径 `D/h=96/144/192` 的六层布局、输入和元数据，不改动 B 基线。三档 L0 格宽分别为 `4`、`8/3`、`2`，物理域 `384×192×192`、球径 12、来流 `0.1`、黏度 `0.0048`、解析初始扰动参数和入口／出口缓冲层的物理宽度 24 相同。缓冲层格数分别设为 6、9、12，避免粗格宽改变时把外边界也一起移动。共用 L5 壳比 B 最薄壳更厚，不能把三档的长程结果与 B 的载荷差当成纯网格误差。

生成器要求三份**同一 AMReX 构建实际写出的**均匀单层探针 `Header`，从中读取 L0 的 BoxArray，不能手写分块算法。库版本和 `amr.max_grid_size=32`、`amr.blocking_factor=2` 必须与后续球体前处理一致；程序核对 `Header` 中的物理域、分块参数、盒边界以及 L0 全覆盖。已保存三份 CPU/OpenMP AMReX 26.11 一 rank 短前处理的 [D96](l0_probe_headers/D96.Header)、[D144](l0_probe_headers/D144.Header)、[D192](l0_probe_headers/D192.Header) 作为静态测试证据；与旧 CUDA 探针的 L0 盒布局逐盒相同，当前 Header 不保存推荐映射。入库时仅去除原始 Header 的行尾空格。目标运行环境改变时，按以下输入分别重建三份探针，再把新 `Header` 传给 T45：

```text
package.path = /absolute/probe/D96/package
geometry.prob_lo = 0 0 0
geometry.prob_hi = 384 192 192
geometry.is_periodic = 0 1 1
amr.n_cell = 96 48 48
amr.max_level = 0
amr.max_grid_size = 32
amr.blocking_factor = 2
case.kind = uniform
case.rho = 1
case.ux = 0.1
case.boundary_x = inlet_outlet
amrex.the_arena_init_size = 0
```

把 `package.path` 和 `amr.n_cell` 分别改成 D144 的 `144 72 72`、D192 的 `192 96 96`，每份输入运行一次 `lbm3d_preprocess`。三份 `Header` 的 SHA-256 会写入各档清单。B 案例及 T41 审计就绪后运行：

```sh
python3 Benchmarks/RefinedSphere3D/T45_three_grid_static.py \
  /path/to/completed-B-case /path/to/B-T41-audit.json \
  /path/to/D96/package/Header /path/to/D144/package/Header \
  /path/to/D192/package/Header /path/to/three-grid-cases
python3 -m unittest Benchmarks/RefinedSphere3D/test_t45_three_grid_static.py
```

共同母布局先在 `D/h=192` 的各层按 8 个索引格向外对齐并补足最粗档两父格守护，然后将所有 L1–L5 Box 索引分别乘 `1/2`、`3/4`、`1`。8 格物理边界在三档对应 4、6、8 个索引格，均满足奇偶父层对齐；`D/h=144` 的 T41 L5 块边为 **2**，其余两档为 **4**。生成器用 `Fraction` 逐盒比较 L1–L5 六个物理边界，要求每一级排序后的完整 Box 集合一致，并记录各级 SHA-256；L0 有效覆盖是同一物理域，实际 AMReX 基础盒数分别为 12、45、54。静态测试用冻结母布局核对五级哈希和 `T41.check_layout`；真正的 B 布局就绪后，需按上述命令重新生成并审查哈希。现有 T42/T44 只生成 `D/h=192` 基线，不能直接当作其他两档。

以当前静态母布局试算，三档每粗步的 `Σ N_l 2^l` 加权更新量分别为 `14.88`、`50.22`、`119.03` 百万；到 `t*=150` 需 `4500`、`6750`、`9000` 粗步。最高档每步比 T42 SAT 宽壳候选多约 `32.5%`；T45 对实际 B 完成布局重算每步及到 `t*=150` 的相对更新量，并写入清单。上述只是格点更新量，不含通信、Surfel 和 I/O。

T45 输出状态为 `prepared_not_run`。每档还必须分布式前处理生成真实球体包，核对球体包 L0 与对应探针 BoxArray 完全一致，按清单块边运行 T41 审计真实切格、源、目标与守护区，再运行 T34 的 0／1／2／10 步 × 1／2／4 rank 整场逐位门槛和固定 `t*=100–150` 物理窗口。只有这些完成后才能按协议检查三档原始载荷差；目前的共同物理补丁证明是**静态布局证明**，不等于真实 Surfel 支撑或 Re=250 物理验收。六次球面剖分若越出共用壳，剖分对照的两份布局须同步加宽。

## Re=250 跨案例数值比较

`T49_re250_cross_case.py` 汇集紧凑 L5 基线、七个单因素变体和三档共同物理补丁网格的已完成 `T35` 结果。输入 JSON 有 `baseline`、`sensitivities`（上述七个名称）和 `grids`（`D96`、`D144`、`D192`）三项；每个案例对象给出绝对路径 `case` 和 `t35`，并可提供 `t36`、`t40`、`t41` 及包含两份结果路径的 `t34`。若提供 `t36`，须同时提供 `t40`。示例对象：

```json
{
  "case": "/path/to/case",
  "t35": "/path/to/long-run/result.json",
  "t36": "/path/to/T36_near_wall.json",
  "t40": "/path/to/T40_fixed_gates.json",
  "t41": "/path/to/T41_support.json",
  "t34": ["/path/to/T34_012/result.json", "/path/to/T34_10/result.json"]
}
```

运行 `python3 Benchmarks/RefinedSphere3D/T49_re250_cross_case.py /path/to/suite.json /path/to/T49_result.json`。脚本核对当前案例包 **Header**、输入和布局的哈希，复算 T40 与 T35／T36 的连接，核对 T41／T34 记录，并核查所有 T35 是否使用相同的求解器二进制哈希及同一个预定时间窗口（`100–150` 或 `150–200`）；每份运行均须在所选窗口末端结束，报告保留每个案例的窗口。它从真实布局验证七种单因素改变及三档 L1–L5 物理 Box 完全一致，且三档的物理域、球心、速度和扰动与审定基线一致。它比较各变体相对基线的原始 `C_D`／平均升力向量模（1%／3%），并以 D192 为分母比较 D144 与 D192（2%／5%）。即使 T40 或 T34 子门槛失败，T49 仍写出可用的跨案例数值差和失败状态；缺失或失败的适用门槛使命令返回非零。基线和最终最细 D192 档要求完整 T40 通过；较粗的 D96／D144 档及单因素对照要求后期阻力和升力稳态，但不要求各自单独满足最细结果的绝对参考误差。求解器哈希或时间窗口不同则报告原始数值差，但状态设为不可比，阈值结果标为未判。T40 使用的协议文件哈希若与当前版本不同，也记录为待核对并返回非零。`cross_case_numeric_passed` 只表示这些数值差通过，输出中的 `full_p2_ibm_acceptance` 始终为 `not_assessed`：持续振荡、近壁连通逆流斑、极薄切格、共同物理初态以及 Re=100／300 仍须分别核查。

## T55：六层球体纯推进加速对照

`T55_l5_speedup.py` 在同一个已完成案例包上顺序运行基线和候选求解器。两者均使用 10 个粗步预热、随后 50 个粗步计时，关闭逐步宏观指标，并将载荷输出间隔设为 1000，避免计时窗内写出载荷行。候选程序只在需要输出的粗步计算载荷，基线程序仍按原实现每步计算；两者使用完全相同的运行输入。结果记录输入、包头及二进制哈希和每次计时；`speedup >= 2` 仅表示计时达到目标，数值正确性仍须用 T34 的 1／2／4 rank 整场逐位测试单独证明。

此脚本要求 `LBM_ENABLE_TEST_HOOKS=ON` 的验证构建。固定 V13 六层、B32、`D/h=96` 球体包的[单次四卡对照记录](v13_d96_l5_speedup_20261204.json)：基线每粗步 `9.519961328 s`，优化后 `4.234442583 s`，本次纯推进计时加速 `2.248×`。另按长程任务的每 10 步载荷设置补测候选程序一次，每粗步 `4.218186961 s`；这是候选程序单独的补测，不作配对加速比。同包 10 粗步的 1／2／4 rank 有效区 19 分量整场及逐层 SHA-256 相同；小球 0／1／2／10 粗步的 12 组整场检查也一致。这是该固定工况的一次计时，不代表其他案例的统计加速或球体 Re=250 物理验收。

```sh
python3 Benchmarks/RefinedSphere3D/T55_l5_speedup.py \
  --baseline /path/to/old/lbm3d --candidate /path/to/new/lbm3d \
  --inputs /path/to/case/inputs --output /path/to/t55-result \
  --ranks 4 --gpu-devices 0,1,2,3
```
