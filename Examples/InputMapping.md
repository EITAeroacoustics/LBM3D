# 用户输入与程序参数对照

配合[配置参数](InputNames.md)使用。前处理和求解入口分别解析本阶段的键。表中现有键用于核对内部语义，用户文件只采用一套命名。

| 新版用户键 | 当前程序键 | 处理规则 |
| --- | --- | --- |
| `package.directory` | `package.path` | 两个阶段共用 |
| `io.hdf5_driver` | 同名 | 前处理和求解均可省略。仅接受 `auto` 和 `mpio`，均使用同步 MPIO，不读取历史分片 |
| `run.mapping`、`run.mapping_weights` | `lbm3d.mapping`、`lbm3d.mapping_weights` | 默认 weighted_sfc，四项权重均为 1。显式 automatic 不接受权重 |
| `run.population_budget_mib` | `lbm3d.population_budget_mib` | 限制各 rank 所有层的 AA 数组有效区和 ghost 总字节数 |
| `checkpoint.prefix`、`checkpoint.interval`、`checkpoint.hdf5_driver` | 同名 | 终态和指定整粗步保存。驱动选项需配合前缀使用，取值限 `auto` 和 `mpio` |
| `restart.path` | 同名 | 原案例包和已完成的独立断点共同启动 |
| `case.type` | `case.kind` | uniform、channel_wmles、tgv、square_duct、sphere_static 同名，fixed_stl 采用 uniform 初态和 STL |
| `surface.stl_file`、`surface.eb_subdivisions`、`sponge.*` | 同名 | 按分层模式及面名限定 |
| `refinement.mode = regions`、区域的 `level`、`lower_corner`、`upper_corner` | `refinement.n_levels`、`refinement.levelN.parent_boxes` | 根据最高层号计层。按物理范围向外取整，统一转换为父层索引闭区间。固定 STL 同层可有多组 |
| `refinement.mode = layout`、`refinement.layout_file` | 同名 | 从文件头读取层数，保持分块 |
| `refinement.coarsen_solid_interior`、`refinement.layout_output` | 同名 | 仅 STL 区域模式可开启粗化或导出 |
| sphere_static 的 `initial.velocity`、`boundary.x_max.density` | `sphere.ux/uy/uz`、`sphere.outlet_density` | 边界对应 sphere.inlet_outlet、sphere.boundary_y、sphere.boundary_z |
| `initial.wake_perturbation_amplitude`、`sphere.center`、`sphere.radius` | `sphere.wake_perturbation_amplitude`、`sphere.center_x/y/z`、`sphere.radius` | 仅球体扰动 |
| `loads.interval_steps` | `ibm.load_interval` | 仅固定 STL |
| `run.benchmark = t16` | `max_step=30`、`lbm3d.timing=1`、`lbm3d.progress_interval=30`、`package.mapping_detail=1`、`amrex.the_arena_init_size=0` | [验证组件专用计时](InputNames.md#验证组件专用计时) |
| `initial.velocity_amplitude` | `tgv.U0` | 仅 TGV，全周期 |
| `force.density_x` | `case.force_x` | 单层 uniform，有限的 x 向体积力密度，缺省 0 |
| channel_wmles 的 `force.density_x` | `channel.force_x` | 正数，单层，x/z 周期 |
| `initial.centerline_velocity`、`initial.profile_exponent` | `channel.centerline`、`channel.exponent` | 初始流向平均剖面 |
| `initial.streak_amplitude`、`initial.roll_amplitude`、`initial.phase_modulation` | `channel.streak`、`channel.roll`、`channel.modulation` | 条带和涡对 |
| `initial.asymmetric_amplitude`、`initial.box_mode_amplitude` | `channel.asymmetric_amplitude`、`channel.box_mode_amplitude` | 非对称扰动和全域模态 |
| `force.density_y` | `duct.force_y` | 仅方管，正的 y 向体积力密度 |
| `plane.output`、`plane.axis`、`plane.cell_index` | `lbm3d.sample_plane_path`、`lbm3d.sample_plane_axis`、`lbm3d.sample_plane_index` | 单层截面前缀，x/y/z 映射为 0/1/2 |
| `plane.position` | `lbm3d.sample_plane_position` | XDMF 物理位置，替代索引。第二截面将 plane 换为 plane2 |
| `series.interval_steps` | `lbm3d.series_interval_steps` | 可选正整数，全部 XDMF 项按完整粗步同步采样，保留起点与终点 |
| `volume.output` | `lbm3d.volume_path` | 单层或分层三维体场前缀，默认关闭 |
| `volume.format` | `lbm3d.volume_format` | `xdmf`（默认）、`plotfile` 或构建时启用的 `cgns`，须指定前缀 |
| `volume.max_staging_mib` | `lbm3d.volume_max_staging_mib` | 仅限后两者，每秩格式展开上限，正整数 MiB，默认 2048 |
| `surface.output` | `lbm3d.surfel_density_path` | 分层 EB2 表面面元质心密度，XDMF |
| `domain.lower_corner`、`domain.upper_corner` | `geometry.prob_lo`、`geometry.prob_hi` | 三个物理坐标 |
| `grid.cell_counts` | `amr.n_cell` | 三个正整数 |
| `grid.max_block_size_cells` | `amr.max_grid_size` | 单值或三轴值，三轴时分别设置 amr.max_grid_size_x/y/z |
| `grid.blocking_factors` | `amr.blocking_factor_x/y/z` | 拆成三项 |
| `boundary.<面>.type` | `case.<面>.type` | 单层 uniform 逐面状态，六面必填，周期成对，写 V25 |
| `boundary.<面>.velocity` | `case.<面>.velocity` | velocity_inlet、far_field，三分量 |
| `boundary.<面>.density` | `case.<面>.density` | density_outlet、far_field，正数 |
| `boundary.{轴}_{min,max}.type` | 固定几何和共用参考状态下，逐面校验后转为轴向参数 | 六面须写齐，按轴键已停用。 `slip_wall` 归为 `symmetry`。球体分别写入 `sphere.inlet_outlet`、`sphere.boundary_y` 和 `sphere.boundary_z` |
| 固定几何的入口和各远场 `velocity` | `case.open_velocity` | 入口、侧向远场和海绵共用，保留独立的初始场。三个分量按 x、y、z 排列，ux > 0 |
| 固定几何的出口和各远场 `density` | `case.outlet_rho` 或 `sphere.outlet_density` | x 高端出口固定密度与 y/z 远场参考密度共用。仅有侧向远场时也适用 |
| `initial.density` | `case.rho` | 初始密度 |
| `initial.velocity` | `case.ux`、`case.uy`、`case.uz` | 拆成三个分量。逐面模式单独读取面值，共用参考模式默认使用初速，可按下一行覆盖 |
| `turbulence.model` | 同名 | laminar（缺省）或 smagorinsky |
| `turbulence.cs` | 同名 | 仅 smagorinsky 必填，有限非负，零值使用分子松弛 |
| `wall.model` | 同名 | resolved（缺省）、单层平壁通道 spalding、固定加密 EB2 单体 eb_wmles。两类壁面函数均要求正的 Smagorinsky 系数 |
| `wall.law`、`wall.sample_height_over_h` | 同名 | 仅 eb_wmles，缺省 spalding 和 1，可选 pge |
| `wall.spalding.kappa`、`wall.spalding.intercept` | 同名 | 两种曲壁律共用的内层参数 |
| `wall.pge.kappa`、`wall.pge.intercept` | 同名 | 仅曲壁 pge |
| `wall.output`、`log.wall_interval_steps` | `lbm3d.wall_path`、`lbm3d.wall_interval` | 曲壁面元输出前缀和粗步间隔。平壁仅支持间隔 |
| `wall.sample_layer` | 同名 | 仅 spalding，缺省 1，从两壁各自向内的采样格层号 |
| `wall.reflection` | 同名 | 仅平壁 spalding。same_cell（缺省）或 shifted_centered，切换算法须从案例包重新开始 |
| `fluid.kinematic_viscosity` | `physics.nu` | 无量纲运动黏度 ν，必须为正 |
| `run.max_steps` | `max_step` | 最大步数，0 表示只初始化 |
| `run.stop_simulation_time` | `stop_time` | 可选，无量纲模拟终止时间 |
| `run.wall_time_limit_seconds` | `lbm3d.wall_time_limit_s` | 可选，实际运行时间上限，程序定期检查 |
| `log.progress_interval_steps` | `lbm3d.progress_interval` | 正整数，首步和终步也会报告 |
| `log.open_mass_balance` | `lbm3d.open_mass_balance` | 开放域质量收支，0 关闭，1 开启 |
| `log.field_summary` | `lbm3d.field_summary` | 单层末态紧凑场摘要，0 关闭，1 开启 |
| `log.metrics_interval_steps` | `lbm3d.metrics_interval` | 0 关闭周期统计 |
| `probe.groups` | `lbm3d.probe_groups` | 空格分隔组名 |
| `probe.<组名>.points_file`、`output_file` | `lbm3d.probe.<组名>.input`、`output` | 点位 CSV 与结果 CSV，路径必须不同 |
| `probe.<组名>.fields` | `lbm3d.probe.<组名>.fields` | density、velocity_x、velocity_y、velocity_z 依次对应 rho、ux、uy、uz |
| `probe.<组名>.interpolation` | `lbm3d.probe.<组名>.interpolation` | linear（默认）按请求坐标三线性插值，cell 读取所在格 |
| `probe.<组名>.interval_steps` | `lbm3d.probe.<组名>.interval_steps` | 正整数 |

均匀流前处理入口应先根据三轴边界生成 `geometry.is_periodic`，只有 periodic 对应 1。示例得到 `0 1 1`。入口在构造网格前设置 `amr.max_level = 0`，固定加密仍由独立的层级参数描述。用户文件不再填写这两项。

## 回归场景

下表列出常用检查。

| 输入 | 预期结果 |
| --- | --- |
| x 周期、y 远场、z 周期 | 由边界推导周期标记 1 0 1。参考密度写入远场，保留独立的初始密度 |
| x 入口出口只有 2 格，或远场轴只有 1 格 | 写包前指出轴、实际格数与最低格数 |
| 有开放面且速度为 0.24 0.20 0 | 各分量均小于 0.3，但矢量模超限，拒绝输入 |
| 只有壁钟限制且值为 0 | 缺少有效停止条件，拒绝启动 |
| 推进 105 步、统计与采样间隔均为 10、3 个探针 | 统计含第 1、105 步。探针共 10 个采样时刻，30 行数据，末次为第 100 步 |
| 示例域上界 x = 128 处放探针 | 拒绝该点并报告点位文件和行号 |
| 省略分块参数 | 记录实际生效的分块值。复现示例时显式指定 32 和 8 8 8，不将其推广至其他案例 |

源码仓库中的集成测试 `Tests/Core/user_config.py` 使用前处理程序与生产求解器运行示例，检查无写入预检、错误输入、V25 包、分组探针、终止记录和多卡一致性。

使用 `--config` 或 `--check-config` 时，前处理按 `case.type` 选择案例。生效配置保留用户填写的名称。例如 `fixed_stl` 与 `uniform` 共用均匀初态，重放 `fixed_stl` 时仍要求 STL 和加密设置。

不带这两个选项时，AMReX 解析开发案例和回归脚本。两种入口通过同一份注册表选择初态工厂。源码中的 `Source/Input/UserInput.cpp` 处理通用输入，`Source/Preprocess/PreprocessInput.cpp` 处理共享前处理设置，`Source/Preprocess/CaseRegistry.cpp` 连接案例专用输入与工厂。`Source/Input/InputSession.cpp` 管理 MPI 初始化、AMReX 参数注入与生效记录。
