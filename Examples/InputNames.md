# LBM3D 配置参数

[返回使用手册](README.md) · [完整示例](UniformFlow/)

适用于 `--config` 和 `--check-config`。使用 UTF-8 文本，每行一个 `键 = 值`，`#` 后为注释。区分大小写，向量用空格分隔。文件路径相对启动目录解析，请使用不含空白、`#` 和 `=` 的路径。命令行只接受一个配置文件，不能追加参数覆盖。

## 1　定义工况　`preprocess.inputs`

修改这里的设置后重新生成案例包。以下示例为 x 向均匀来流，y、z 向周期。

```ini
# 案例与输出目录
case.type = uniform
package.directory = package-v1

# 计算域与基础网格，按 x y z 排列
domain.lower_corner = 0 0 0
domain.upper_corner = 128 64 64
grid.cell_counts = 128 64 64

# 初始速度同时用作入口速度
initial.density = 1.0
initial.velocity = 0.02 0 0

# x 低端进流，高端出流
boundary.x = velocity_inlet_density_outlet
boundary.y = periodic
boundary.z = periodic
# 出口固定密度，侧向远场也使用此值
boundary.reference_density = 1.0
```

**填写规则**　上例各项显式填写，只有启用开放面时才填写 `boundary.reference_density`。物理量均为无量纲值。坐标与速度各填三个有限数，格数填三个正整数。每轴上界须大于下界。各轴长度除以对应格数应得到相同格宽，本例为 1。

**边界配对**　每个轴填写一项，同时确定该轴两端。程序据此推导周期性。

| 取值 | 适用轴 | 两端条件 |
| --- | --- | --- |
| `periodic` | x、y、z | 周期连接 |
| `symmetry` | x、y、z | 镜面对称 |
| `no_slip_wall` | x、y、z | 静止无滑移壁面 |
| `velocity_inlet_density_outlet` | x | 低端指定速度，高端指定密度 |
| `far_field` | y、z | 两端开放远场 |

- x 采用入口和出口时，x 至少 3 格，y、z 各自可选周期、对称或远场。每个远场轴至少 2 格。开放面不能与非零体积力组合。
- 初始密度和边界参考密度均须为有限正数。x 出口固定密度与侧向远场共用 `boundary.reference_density`。即使只有侧向远场，也需填写此项。
- 入口和远场共用 `initial.velocity`。启用开放面时，速度矢量的模须小于 0.3。此输入检查不能保证演化过程满足 Ma < 0.3。

## 2　设置求解　`run.inputs`

仅修改本文件或探针点表时复用原包。每次都从包内初态第 0 步开始。

```ini
package.directory = package-v1
fluid.kinematic_viscosity = 0.06
run.max_steps = 100
```

前两项必填。案例包目录须指向已完成的前处理结果。运动黏度 ν 必须为有限正数。按雷诺数设置时，使用同一无量纲体系下的参考速度 U 和参考长度 L 计算 ν = UL/Re。

**停止条件至少启用一项。** 多项并用时，首次检测到任一条件满足即结束。分层计算的步数和采样间隔均按基础网格计。

| 参数 | 含义 | 取值 |
| --- | --- | --- |
| `run.max_steps` | 最大推进步数 | 非负整数，0 仅初始化 |
| `run.stop_simulation_time` | 模拟终止时间 | 有限正数，无量纲。完成整步后达到或越过该值即停止 |
| `run.wall_time_limit_seconds` | 推进阶段耗时上限 | 有限非负数，单位秒。默认 0，关闭 |

壁钟计时从初始化完成后开始，在第 1 步和每 4 步结束时检查。提交集群作业时，为初始化、检查间隔和末态输出预留时间。

## 3　按需添加

### 日志与探针　追加到 run.inputs

```ini
log.progress_interval_steps = 20
log.metrics_interval_steps = 10

probe.groups = centerline
probe.centerline.points_file = points.csv
probe.centerline.output_file = centerline.csv
probe.centerline.fields = density velocity_x velocity_y velocity_z
probe.centerline.interval_steps = 10
```

进度间隔为正整数，默认 100 步。统计间隔为非负整数，默认 0，关闭周期统计。首步和终步也会报告进度，并在启用统计时输出指标。

**探针只在采样间隔的正整数倍步采样。** 不采第 0 步，终步不额外补采。例如运行 105 步、间隔 10 步时，最后一次采样在第 100 步。若运行不足 10 步，结果文件只有表头。

省略探针段即可关闭采样。启用后，每组指定点表、输出文件、字段和正整数采样间隔。组名唯一，只用字母、数字和下划线，多组用空格分隔。字段可从示例四项中任选，不能重复。

[点表](UniformFlow/points.csv)首行固定为 `x,y,z`，每组 1 至 65,536 个点，每行一个物理坐标。各轴须满足下界 ≤ 坐标 < 上界，本例 x = 128 越界。采样取该点所在的最细有效格，未做空间插值。结果列名保留 `rho ux uy uz`。

每组输出须指向案例包外、已有目录下的新文件。正式运行独占创建 `.partial` 临时文件。写完后通过同目录硬链接发布，再移除临时文件，输出文件系统须支持硬链接。若运行中出现同名结果，发布失败并保留临时文件，不会覆盖已有结果。预检和启动时若发现已有结果、同名临时文件或路径冲突，会拒绝运行。并发作业请使用独立输出目录。

### 并行分块　追加到 preprocess.inputs

```ini
grid.max_block_size_cells = 32
grid.blocking_factors = 8 8 8
```

第一项为单块沿各轴的最大格数，第二项为三轴分块对齐因子。调整分块不改变总格数。默认值分别为 `32` 和 `8 8 8`，发布模板显式列出。对齐因子必须为 2 的非负整数次幂，且同时整除对应方向的格数和单块最大格数。x 入口和出口所在块沿 x 至少需要两格。

## 4　报错示例

```text
run.inputs:2  fluid.kinematic_viscocity = 0.06 — did you mean fluid.kinematic_viscosity?
```

把第 2 行的键改为 `fluid.kinematic_viscosity`，再运行 `lbm3d --check-config run.inputs`。缺少必填项时按提示补齐。检查成功只说明本阶段的配置通过检查。
