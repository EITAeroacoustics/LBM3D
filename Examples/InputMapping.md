# 用户输入与程序参数对照

配合[配置参数](InputNames.md)使用。前处理和求解入口分别解析本阶段的键。表中现有键用于核对内部语义，用户文件只采用一套命名。

| 新版用户键 | 当前程序键 | 处理规则 |
| --- | --- | --- |
| `package.directory` | `package.path` | 两个阶段共用 |
| `case.type` | `case.kind` | 沿用案例类型值 |
| `domain.lower_corner`、`domain.upper_corner` | `geometry.prob_lo`、`geometry.prob_hi` | 三个物理坐标 |
| `grid.cell_counts` | `amr.n_cell` | 三个正整数 |
| `grid.max_block_size_cells` | `amr.max_grid_size` | 每个网格块沿单轴的最大格数 |
| `grid.blocking_factors` | `amr.blocking_factor_x/y/z` | 拆成三项 |
| `boundary.x/y/z` | `case.boundary_x/y/z` | x 的 `velocity_inlet_density_outlet` 对应 `inlet_outlet`，其余已有取值沿用 |
| `boundary.reference_density` | `case.outlet_rho` | x 高端出口固定密度与 y/z 远场参考密度共用。仅有侧向远场时也适用 |
| `initial.density` | `case.rho` | 初始密度 |
| `initial.velocity` | `case.ux`、`case.uy`、`case.uz` | 拆成三个分量，共用开放面参考速度 |
| `fluid.kinematic_viscosity` | `physics.nu` | 无量纲运动黏度 ν，必须为正 |
| `run.max_steps` | `max_step` | 最大步数，0 表示只初始化 |
| `run.stop_simulation_time` | `stop_time` | 可选，无量纲模拟终止时间 |
| `run.wall_time_limit_seconds` | `lbm3d.wall_time_limit_s` | 可选，实际运行时间上限，程序定期检查 |
| `log.progress_interval_steps` | `lbm3d.progress_interval` | 正整数，首步和终步也会报告 |
| `log.metrics_interval_steps` | `lbm3d.metrics_interval` | 0 关闭周期统计 |
| `probe.groups` | `lbm3d.probe_groups` | 空格分隔组名 |
| `probe.<组名>.points_file`、`output_file` | `lbm3d.probe.<组名>.input`、`output` | 点位 CSV 与结果 CSV，路径必须不同 |
| `probe.<组名>.fields` | `lbm3d.probe.<组名>.fields` | density、velocity_x、velocity_y、velocity_z 依次对应 rho、ux、uy、uz |
| `probe.<组名>.interval_steps` | `lbm3d.probe.<组名>.interval_steps` | 正整数 |

均匀流前处理入口应先根据三轴边界生成 `geometry.is_periodic`，只有 periodic 对应 1。示例得到 `0 1 1`。入口在构造网格前设置 `amr.max_level = 0`，固定加密仍由独立的层级参数描述。用户文件不再填写这两项。

## 回归场景

| 输入 | 预期结果 |
| --- | --- |
| x 周期、y 远场、z 周期 | 由边界推导周期标记 1 0 1。参考密度写入远场，保留独立的初始密度 |
| x 入口出口只有 2 格，或远场轴只有 1 格 | 写包前指出轴、实际格数与最低格数 |
| 有开放面且速度为 0.24 0.20 0 | 各分量均小于 0.3，但矢量模超限，拒绝输入 |
| 只有壁钟限制且值为 0 | 缺少有效停止条件，拒绝启动 |
| 推进 105 步、统计与采样间隔均为 10、3 个探针 | 统计含第 1、105 步。探针共 10 个采样时刻，30 行数据，末次为第 100 步 |
| 示例域上界 x = 128 处放探针 | 拒绝该点并报告点位文件和行号 |
| 省略分块参数 | 记录实际生效的分块值。复现示例时显式指定 32 和 8 8 8，不将其推广至其他案例 |

[集成测试](../Tests/Core/user_config.py)使用前处理程序与生产求解器运行示例，检查无写入预检、错误输入、V7/V9 包、分组探针、终止记录和多卡一致性。

不带 `--config` 或 `--check-config` 时仍由 AMReX 解析开发案例和回归脚本。用户输入仅开放均匀流前处理和通用求解选项。项目键的校验与映射集中在 [UserInput.cpp](../Source/Input/UserInput.cpp)，MPI 初始化、AMReX 参数注入与生效记录由 [InputSession.cpp](../Source/Input/InputSession.cpp) 管理。
