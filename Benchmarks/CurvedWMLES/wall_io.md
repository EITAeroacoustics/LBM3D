# 固定 EB2 曲壁的输入、采样与续算

生产程序 `exaflow` 提供两种壁面律。未指定壁面模型时仍为普通 `resolved`，单层平壁通道继续使用 `wall.model = spalding`。曲壁的几何、入射收集和 [J 高阶矩再入射](j_acceptance.md)均固定，用户只选择壁面律和采样参数。[生产接入验证](production_results.md)记录了合并前的分支验证结果。

## 最小配置

以下为已有四层 V25 球体包的求解文件示例。用 `exaflow --check-config run.inputs` 预检，再用 `exaflow --config run.inputs` 启动。多卡沿用项目每个 MPI 进程绑定一张 GPU 的启动方式。

```ini
package.directory = package
run.max_steps = 12
fluid.kinematic_viscosity = 0.000012
turbulence.model = smagorinsky
turbulence.cs = 0.16
wall.model = eb_wmles
wall.law = pge
```

删除最后一行或改为 `wall.law = spalding` 即采用曲壁 Spalding。只接受固定加密、最细层含 EB2 面元、单体、零体力的情形。正系数 Smagorinsky 可与 [L0 Type II 缓冲](les_sponge.md)联用。自动使用 V25 中的几何数据，无需另建壁距场或指定施加层数。

| 输入 | 默认值 | 约束与作用 |
| --- | --- | --- |
| `fluid.kinematic_viscosity` | 必填 | 正有限的无量纲分子运动黏度，按本层格宽换算 |
| `turbulence.model`、`turbulence.cs` | 曲壁必填 | smagorinsky 和正有限系数 |
| `turbulence.filter_width_ratio` | 1 | 正有限的滤宽与格宽之比，与取样高度独立 |
| `wall.law` | spalding | eb_wmles 下可选 spalding、pge |
| `wall.sample_height_over_h` | 1 | 有限且在 (0,2] 内，目标距离与最细格宽之比 |
| `wall.spalding.kappa`、`wall.spalding.intercept` | 0.40、5.5 | 两律共用的内层参考，κ 为正，指数和斜率可表示 |
| `wall.pge.kappa`、`wall.pge.intercept` | 0.41、5.0 | 仅限 pge。κ 正有限，截距及二者的乘积有限 |

曲壁拒绝平壁的 `wall.kappa`、`wall.intercept`、`wall.sample_layer` 和 `wall.reflection`。PGE 的过渡端点固定为 5 和 35。没有 SDF、再入射类型、摩擦倍数或全域收支修正开关。模型解析和断点标识见 [ModelOptions](../../Source/Application/ModelOptions.cpp)。

## 采样与摩擦

- [速度采样](../../Source/IBM/WallVelocityPlan.cpp)从面元质心沿流体方向定位目标，在周围 3×3×3 邻域选最接近且经开放面连通的整格。采用实际法向投影距离，指定高度不会扩大搜索范围。缺少样本时报出切格位置。牵引施加到 EB2 入射支撑及其分担格，按面积份额分配一次。零体积格冷启动为静止状态，推进时与流体隔离。
- [Smagorinsky](../../Source/LBM3D/Smagorinsky.H)由非平衡应力修正体内碰撞。壁面律计算 Re_y 和 y⁺ 使用分子黏度，不重复叠加 SGS 黏度。[PGE-WM](../../Source/IBM/PressurePlan.H)在 Spalding 参考 y⁺ 大于 5 时混入对数分支，达到 35 后使用全部对数分支。β = y max(∂ₛp,0)/(ρ Uₜ²)，令 x = Uₜ/uτ，求解 κ(x−B) + ln(x/Re_y) + ln(1+βx²) = 0。零切速给出零目标剪切。零压梯度只关闭逆压增量，外层仍使用对数律。
- [压力梯度](../../Source/IBM/PressurePlan.cpp)依据相邻同向、连通的 EB2 面元质心构造切平面最小二乘模板。启动时跨分区核对几何、孔隙和仿射一致性。每个细步按远端面元去重交换碰后密度，按固定顺序计算切向压力梯度。退化模板、非法密度、求根失败或 J 局部矩检查失败会终止运行。

## 可选输出

```ini
log.metrics_interval_steps = 1
loads.interval_steps = 1
log.wall_interval_steps = 2
wall.output = wall
checkpoint.prefix = state
```

- 启动记录 `EB_WMLES` 列出版本和参数来源，`# model_level` 列出格宽、分子松弛时间和 SGS 系数，`WALL_SAMPLING` 列出距离和偏移。PGE 另报 `PGE_PLAN` 的跨分区请求数、计算次数和模板误差。
- 常规指标记录最小密度、最小分布和最大 Ma 及其位置。开放边界可选 `log.open_mass_balance = 1`。独立球体验证另有全域质量与动量收支。诊断不反馈给推进。
- `log.wall_interval_steps` 以粗步计，0 关闭。启用后 `INCIDENT_CHECK` 给出从本次初始化或恢复起的细步数、J 附加项零阶和一阶矩误差峰值及最大增量，均按最细格体积归一。`EB_WALL_SAMPLE` 取该粗步最后一个细步的壁面响应，记录面积、y⁺ 极值和面积均值、逆压面积占比、压力梯度范围、求根残差、目标与实加剪切误差及各分量合力。
- `wall.output` 需要正的壁面诊断间隔和不带扩展名的新前缀。省略时只写壁面摘要。指定后生成并行 HDF5 数据和 XDMF 点集。使用同步 MPIO 单文件归档。每个面元一行，静态字段在首帧，读者按最细层 `ijk` 匹配不同分区。多帧时组名为 `Step_粗步号`。
- [面元输出](../../Source/Application/EbWallOutput.cpp)中 `points` 为 EB2 质心，`normal` 指向固体，`area` 是分担后汇总的物理面积，`distance_over_h` 为实际法向格距。动态字段含 `sample_velocity`、`rho`、`u_tau_ref`、`yplus_ref`、`u_tau`、`yplus`。PGE 量 `dp_ds` 为格子单位沿切向速度的压强梯度，`beta`、`pge_blend` 与 `root_residual` 分别为生效的逆压参数、混合权重与根残差。纯 Spalding 时这四项为零。
- `normal_force` 为扣除单位密度静止参考后的法向动量交换力，`static_pressure_force` 为 (ρ−1)A n/3。`target_shear_force` 和 `shear_force` 是目标与实际施加的切向力。`force` 是实际离散反力，包含离散各向同性压力的贡献。各项方向均按固体受力。静压积分和法向动量交换可分别核对，不能简单相加。比较每个粗步的总反力与力矩使用 `loads.interval_steps` 的 `LBM_IBM_LOAD`，它平均该粗步内全部细步，与最后细步瞬时量有不同时间口径。

## 断点

通过 `restart.path = state_5` 指定已有断点，另选新输出前缀。续算直接恢复 AA 分布，按新分区重建静态采样和通信计划。壁面律无需历史状态。几何版本、J 版本、采样版本和高度、壁面律及全部生效常数进入物理身份。显式默认与省略默认可以互续。变更输出频率或卡数可以续算，改变壁面律、有效常数或高度应从包初态重算。
