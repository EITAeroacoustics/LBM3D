# RefinedSphere3D 联合契约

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

V12 通过 `VisMF` 按层分布式写入和读取四分量初态，按实际 BoxArray 重建覆盖关系；L0～L2 只保存未被子层覆盖的流体体积／质心记录，L3 保存 Surfel 方向与支持。推荐块映射仅在 rank 数及硬件签名匹配时使用，否则由 AMReX 重新分配。本路径是静态 2:1 分层、固定球面、x 向入口／出口和 y／z 周期边界的结构与短程数值试算；10 个粗步不能用于 Re=250 阻力、升力或尾迹验收，也不提供三维全场或精确 Restart。

`T34_sparse_sphere_bits.py` 对 T33 已生成的 V12 包做 0／1／2／10 粗步、1／2／4 卡整场回归。它通过 FIFO 读取四层各盒有效区的 19 个 AA 存储分量，逐层计算 SHA-256 并比较不同 rank 的结果，同时检查子层步数、流体体积、质量与每步载荷；约 163 MB 的单次字节流只逐次处理，不保存全场文件。需要另行构建测试目标 `lbm3d_refined_surfel_contract`：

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

## T35：复用 V12 包的 Re=250 物理试算

`T35_re250_sparse.py` 只读取已完成的 V12 案例包和输入文件，不重新前处理或写出三维全场。它运行指定粗步数，在 `loads.csv` 保存逐次采样的阻力和两个横向升力系数，在 `result.json` 保存后期窗口统计、流体质量、哈希和完成状态。可选 `--export-center-plane` 在终态生成具有真实粗细单元的 ParaView 中心截面；`--measure-step-time` 另跑 10 步预热、50 步计时，要求启用测试钩子的构建，并保持载荷收集路径但不在计时窗输出载荷。脚本的 `trial_complete` 只表示计算和诊断完整，不自动宣称物理验收；物理判据见 [P2-IBM 球体物理验收协议](ACCEPTANCE.md)。

```sh
python3 Benchmarks/RefinedSphere3D/T35_re250_sparse.py \
  /path/to/lbm3d /path/to/T33-run-directory/inputs /path/to/new-T35-directory \
  --ranks 4 --steps 1200 --load-interval 10 \
  --window-start-tstar 10
```

当前 V12 包的粗层 `dt=2`、`U∞=0.1`、`D=12`，故 `t*=coarse_step/60`；上例只到 `t*=20`，用于观察演化，不能判定后期稳态。与既有单层 `t*=150` 试算对应的是 9000 个粗步。载荷采样会启用逐细步载荷归约，长程运行的时长应使用同样启用载荷的短窗计时估算，不能直接采用 `ibm.load_interval=0` 的性能数据。Re=250 的误差与敏感性门槛见 [验收协议](ACCEPTANCE.md)；域尺寸、粗细界面、网格和球面剖分尚未完成物理验收。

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

## T36：球面切割格近壁速度诊断

`T36_near_wall.py` 读取 V12 包中 L3 的 `Surfels/Box_*` 流体体积和质心，选择球体迎风面 `-0.9 ≤ n_x ≤ -0.2` 的切割格，按流体体积分数分组，单列小于 `10⁻⁴`、`10⁻³` 和 `10⁻²` 的极薄切割格。`prepare` 为每个切割格生成一个格心采样点，并尽可能沿向外法向寻找一个完整流体格作参照；`analyze` 读取终态 `sample_points_output.csv`，报告切向速度反向的格数比例和流体体积比例、体积加权平均 `u_t/U∞`、最小 `u_t/U∞`，以及外侧参照为正时的配对反向比例。实际求解器读取的是格点宏观量，质心用于选取近壁格和确定切向方向，不执行质心插值。此诊断不自动判定 Re=250 物理验收。

```sh
python3 Benchmarks/RefinedSphere3D/T36_near_wall.py prepare \
  /path/to/V12-package points.csv near_wall_metadata.json
python3 Benchmarks/RefinedSphere3D/T35_re250_sparse.py \
  /path/to/lbm3d /path/to/T33-run-directory/inputs /path/to/T35-run-directory \
  --steps 1200 --sample-points-input /absolute/path/to/points.csv
python3 Benchmarks/RefinedSphere3D/T36_near_wall.py analyze \
  near_wall_metadata.json /path/to/T35-run-directory/sample_points_output.csv \
  near_wall_summary.json
```

默认球心 `(96,96,96)`、计算域起点 `(0,0,0)`、半径 6、L3 格宽 0.25、来流速度 0.1；若案例改变，`prepare` 的 `--center`、`--prob-lo`、`--radius`、`--cell-width` 和 `--speed` 必须与案例一致。诊断输入应与实际运行包保持一致；摘要记录包头 SHA-256，以便回溯。

若只看更靠迎风正面的 L3 切割格，可在 `analyze` 命令后加 `--normal-x-max -0.6`；它复用完整采样文件，仍校验所有点，但摘要只统计 `-0.9 ≤ n_x ≤ -0.6` 的格点，并记录筛选后的格数。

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

其余两个候选目录名为 `downstream_plus_64` 和 `lateral_period_256`。入口移到负坐标后，`T36_near_wall.py prepare` 须传入 `--prob-lo -64 0 0`；横向扩大后须传入 `--center 96 128 128`。`T34_sparse_sphere_bits.py --case-manifest` 会核对输入和布局哈希、几何设置与动态域体积，再执行 0／1／2／10 步 × 1／2／4 卡整场逐位门槛。当前三个候选尚未经过 GPU 前处理、短程逐位或长程物理试验。

## 网格敏感性案例准备

`generate_grid_sensitivity_cases.py` 保持四层、物理域 `384×192×192`、球径 12、`U∞=0.1`、球面剖分五级及物理缓冲层宽度 24，生成最细球径 D32 和 D64 两档；现有 L1/L2 尾流案例为 D48 中档。L0 格宽依次为 3、2、1.5，球面最细格宽为 0.375、0.25、0.1875。生成器将细层盒边界映射到相邻偶数索引，并仅补足必需的两父格守护区；因此各档补丁的物理边界接近但不逐点相同，最细层盒边界相对 D48 的最大偏移分别为 0.25 和 0.125。界面位置须另做敏感性试验。

```sh
python3 Benchmarks/RefinedSphere3D/generate_grid_sensitivity_cases.py \
  /path/to/new-grid-cases
```

请在 GPU 工作站生成并使用 `D32/inputs`、`D64/inputs` 分别运行前处理、`T34_sparse_sphere_bits.py --case-manifest` 和 `T35_re250_sparse.py`，命令形式与上面的域尺寸案例相同；`T36_near_wall.py prepare` 对两档须分别指定 `--cell-width 0.375`、`--cell-width 0.1875`。生成器只完成 CPU 布局与解析球面的一格邻域覆盖检查，尚未通过 GPU 案例包、Surfel 支撑、1／2／4 卡逐位或长程物理门槛。
