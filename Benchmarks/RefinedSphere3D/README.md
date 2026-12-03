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

显式传入 `--export-center-plane` 时，终态另写 `center_y.vtk`，可由 ParaView 直接打开；同时保存少量 `centerline_points.csv`／`centerline_values.csv` 用于尾迹速度检查。VTK 在最细层均匀 x–z 坐标上显示最高有效层的宏观量，并附 `refinement_level`；粗层格值在对应细像素上复制。默认 D48 案例请求物理 `y=96`，实际取包含该位置的最细格中心 `y=96.125`。球体内部格点的宏观量没有流体物理含义，查看时应按球心与半径遮罩；该截面不包含 Surfel 流体体积分数。诊断运行与纯推进效率计时分开执行。

首轮 4 卡、80 粗步短程试算均正常结束：[三级球面剖分](re250_d48_sub3_pilot_20261203.json)的前处理／求解时间约 7.4／25.9 秒，[五级球面剖分](re250_d48_sub5_pilot_20261203.json)约 55.9／57.5 秒；五级剖分的 GPU Arena 已用峰值为每卡约 1.04～1.09 GB。两次终点仅 `t*=0.67`，载荷窗口尚处于起始瞬态，不作阻力或升力精度判据。

[五级剖分的几何统计](re250_d48_sub5_geometry_20261203.json)有 10,736 个切割格，其中 2,624 个流体体积分数低于 0.1，最小正值约 `9.06e-7`；固体体积与曲面面积分别为解析球的 99.853% 和 99.920%。这说明补丁层厚不能代替极薄切割格的数值验收。
