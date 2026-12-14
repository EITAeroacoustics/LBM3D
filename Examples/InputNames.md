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

**选择初始场**　所有案例都要填写域、网格、包目录和三轴边界。以下专用键互斥，均须显式给出。使用不属于当前案例的键时预检会报错。

| `case.type` | 专用键 | 边界 |
| --- | --- | --- |
| `uniform` | `initial.density` 为正数，`initial.velocity` 为三分量速度 | 见下表 |
| `fixed_stl` | 同 uniform，另需 STL 和分层设置 | x 周期或入口出口，y/z 可选周期、对称或远场 |
| `sphere_static` | 三分量 `initial.velocity`、球体 STL 和分层设置，可选尾流扰动 | 同 fixed_stl，y 和 z 可分别选择 |
| `tgv` | `initial.velocity_amplitude` 为有限的无量纲速度振幅 | 三轴均为 `periodic` |
| `square_duct` | `force.density_y` 为有限正的无量纲 y 向体积力密度，初态为静止、密度 1 | y 为 `periodic`，x 和 z 为 `no_slip_wall` |

**边界配对**　每个轴填写一项，同时确定该轴两端。程序据此推导周期性。

| 取值 | 适用轴 | 两端条件 |
| --- | --- | --- |
| `periodic` | x、y、z | 周期连接 |
| `symmetry`、`slip_wall` | x、y、z | 镜面对称和理想自由滑移采用同一镜面反射 |
| `no_slip_wall` | x、y、z | 静止无滑移壁面 |
| `velocity_inlet_density_outlet` | x | 低端指定速度，高端指定密度 |
| `far_field` | y、z | 两端开放远场 |

也可按[小球模板](RefinedSphere3D/preprocess.inputs)填写 `boundary.x_min.type` 至 `boundary.z_max.type` 六项。按轴和逐面写法二选一。逐面写法中 x 入口和出口分别用 `velocity_inlet` 和 `density_outlet`。其他同轴两面须为相同的数值类型，例如 y 低面可填 `slip_wall`，高面填 `symmetry`。配置摘要保留原名，案例包和求解日志均记为 `symmetry`。不提供有限滑移长度。

- x 采用入口和出口时，x 至少 3 格，y、z 各自可选周期、对称或远场。每个远场轴至少 2 格。开放面不能与非零体积力组合。
- 初始密度和边界参考密度均须为有限正数。x 出口固定密度与侧向远场共用 `boundary.reference_density`。即使只有侧向远场，也需填写此项。
- 入口和远场共用 `initial.velocity`。启用开放面时，速度矢量的模须小于 0.3。此输入检查不能保证演化过程满足 Ma < 0.3。

### 固定几何和局部分层

- `surface.stl_file` 指向与域同坐标系的标准二进制 STL。要求单个闭合、外向、无自交、属数为零的固体。凸体和非凸体共用 EB2。可选 `surface.eb_subdivisions` 取 2、4 或 8，默认 4。预检会重建最细层几何并核验输运支撑和闭合，可能耗时较长。更换 STL 或修改加密设置后须写新包。
- 单层不填加密项。固定 STL 必须分层，选择下文的区域模式或精确布局。全周期 uniform 和 tgv 支持区域模式，每层一个长方体。带体积力的方管不支持分层。
- sphere_static 可选 `initial.wake_perturbation_amplitude`，默认 0。正值时还须填写 `sphere.center` 的三个坐标和正数 `sphere.radius`，仅用于定位扰动，几何始终读取 STL。
- STL 案例启用缓冲需要 x 入口出口。各面厚度独立设置，允许开放面和法向参考速度为零的 y/z 镜面，周期面和无滑移面禁止启用。以 x 低端为例，`sponge.x_min.thickness_cells` 为 L0 格数，未指定时关闭。启用后可填 `sponge.x_min.maximum_strength`，默认 0.15。其余面使用 x_max、y_min、y_max、z_min、z_max。第一细层与缓冲区至少隔一粗格。

### 用物理坐标指定加密区域

在 `preprocess.inputs` 中填写。下面的区域适用于算域 [0,32)³、基础网格 32³ 的[分层 TGV](RefinedTGV/preprocess.inputs)。

```ini
refinement.mode = regions
refinement.center.level = 1
refinement.center.lower_corner = 8 8 8
refinement.center.upper_corner = 24 24 24
```

- 将 `center` 换成有意义的名称，小写字母开头，后接小写字母、数字或下划线。每个区域写齐三项，顺序不限。角点按 x、y、z 填无量纲物理坐标，下界包含，上界不含。前处理向外对齐到父层格面。
- L0 为基础层。细层从 1 到 16 连续编号，最高层号加一为总层数。每层间距减半，固定 2:1。先定义父区，再给出嵌在其中的更细区域，四周至少留两父格。固定 STL 同层可填多个区域，取并集，实际分块可扩大。参见[近场与尾流示例](RefinedSphere3D/preprocess.inputs)。
- 固定 STL 的区域模式默认 `refinement.coarsen_solid_interior = true`。保留流体、切割格、反射输运及梯度支撑和层间嵌套需要的完整块。仅从最细层向内逐级移除确认纯固体且父层可接管的整块，最低到 L0。各层分块由 AMReX `BoxArray` 统一管理，保留块的范围与相对顺序不变。不会切碎现有块，也不固定保留一圈块。设为 `false` 可保留原分块。无 STL 或精确布局模式不得开启。

### 导出和复用精确布局

在案例目录运行 `lbm3d_preprocess --check-config preprocess.inputs`。`REGIONS` 显示请求格数，`# refinement` 显示最终的网格间距 `dx`、块数 `blocks` 和格数 `cells`。开启固体粗化时，`SOLID_COARSEN` 还会报告各层移除块数和格数。零块表示没有可安全移除的完整块。预检不写包或布局文件。正式生成使用 `lbm3d_preprocess --config preprocess.inputs`。

无 STL 的矩形补丁会保留向外取整后的覆盖范围，边缘块可能小于常规对齐尺寸。固定 STL 的区域允许 AMReX 根据分块扩大覆盖。粗化可能增加内部粗细层界面，建议比较实际推进时间和显存，再决定是否开启。做开关对照时请使用不同的包目录和布局输出文件。

固定 STL 区域模式可加 `refinement.layout_output = actual.txt`，指向已有目录下的新文件。正式前处理会导出最终分块。复用时保持几何、基础网格和算域一致，更换包目录，将全部 `refinement.*` 项替换为以下两行。

```ini
refinement.mode = layout
refinement.layout_file = actual.txt
```

格式见 [layout.txt](FixedSTL/layout.txt)。文件头含版本、总层数及总块数。每行依次填层号、该层三个全局下界索引和三个全局上界索引，索引从零开始且上界不含。L0 必须完整覆盖算域。细层每个块的下界和不含端点的上界都须为偶数。将细块索引除以 2 并向六面各扩两格后，整个区域须落在父层有效块的并集内。父层内部的空洞也会触发预检错误。精确布局保留块顺序和范围，MPI rank 数可以变化。

旧用户文件需删除 `refinement.n_levels`。原 tagged 文件中每六个坐标拆成一个命名区域。原 nested 文件的父层闭区间索引按每轴换算为物理坐标，下界为域起点加下标乘父层间距，上界为域起点加（上标 + 1）乘父层间距。求解时只读取案例包，无需再次提供布局。

## 2　设置求解　`run.inputs`

固定 STL 的 `loads.interval_steps` 以粗步计，正整数启用周期载荷日志，0 关闭。

T16 验证版单层计时单独填写 `run.benchmark = t16`、`package.directory`、`fluid.kinematic_viscosity`，可选 `run.max_steps = 60`。禁止其他求解项。预热 10 步后计时 50 步，不写求解配置副本或任何场、探针与断点。请保留原始输入和标准输出。

仅修改本文件或探针点表时复用原包。未指定 `restart.path` 时从包内初态第 0 步开始。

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

### 单层终态截面　追加到 run.inputs

以下三项同时填写或全部省略。轴名为小写 x、y 或 z，格索引从 0 到该轴格数减 1。输出文件名以 `.csv` 结尾，位于案例包之外的已有目录，须使用新文件名。表头为 `i,j,k,rho,ux,uy,uz`。方管模板在 y 轴第一个格心输出 x-z 截面。

```ini
plane.output_file = sample_plane.csv
plane.axis = y
plane.cell_index = 0
```

### Parallel HDF5 终态体场、截面与 EB2 表面

使用启用并行 HDF5 的求解器。在五层小球案例的 run.inputs 中可追加以下设置。各项可以独立选用。三维体场默认关闭，显式请求后默认只写终态。

```ini
plane.output_file = center_y.xdmf
plane.axis = y
plane.position = 96
plane2.output_file = center_z.xdmf
plane2.axis = z
plane2.position = 96
surface.density_file = surface.xdmf
volume.output_file = volume.xdmf
```

单层可用上一节的 `cell_index` 配合 `.xdmf`。分层用物理坐标 `position`，取包含该位置的最细网格格心，不能同时指定索引。截面仍按各层实际格宽输出。表面要求含 EB2 面片的分层包。

扩展名 `.h5` 和 `.xdmf` 都生成一对同名文件。请在案例包外已有目录选用新名称，同名 `.xdmf.tmp` 也须空出。将文件成对移动，在 ParaView 打开 `.xdmf` 并选择 XDMF 3 读取器。截面密度与速度选 Cell Data，表面密度选 Point Data。科学输出与下节的续算配置相互独立。

打开 `volume.xdmf` 选择 XDMF 3 读取器并 Apply，在 Threshold 中选择单元字段 `fluid_valid`，上下限都填 1，Apply 后再按 `rho` 或 `velocity` 着色。原始块包含被更细层覆盖的格子和全固体格，其密度及速度为 NaN。截面已经剔除这些格子。切格保留整格形状，真实壁面由 `surface.xdmf` 提供。积分权重使用 `fluid_fraction` 乘格体积。

### 科学场时间序列　追加到 run.inputs

在上述配置中选取至少一项 XDMF 输出，再加入以下可选设置。省略时仍使用终态格式。

```ini
series.interval_steps = 100
```

- 间隔为正整数，以完整 L0 粗步计。所有选中的 XDMF 字段共用同一时刻。先写本次初态或恢复态，然后在绝对步号为间隔整数倍时写帧，最后补上实际终态。同一步只写一次，包括零步运行。
- 例如，从第 150 步恢复，间隔 100，终步 320，得到 150、200、300、320 步。续算须用新的输出名称。ParaView 时间轴显示求解器的无量纲物理时间，等于粗步号乘粗层时间步长。
- 每个输出项仅有一个 `.h5` 和一个 `.xdmf`。作业正常结束后打开 `.xdmf`，选 XDMF 3 读取器并 Apply，用时间控件切换或播放。运行期间 `.xdmf.tmp` 还未发布。中断后保留原文件，使用独立的有效断点续算。
- 该选项不改变探针、CSV、VTK 或断点频率。体场较大，可仅选择截面和表面。

### 断点与分区　追加到 run.inputs

| 参数 | 用法 |
| --- | --- |
| `checkpoint.prefix` | 输出目录前缀，例如 `state`。启用后在终态写 `state_步号`，父目录须已存在，同名目录受保护。 |
| `checkpoint.interval` | 可选正整数，额外按基础网格步数间隔保存。 |
| `checkpoint.hdf5_driver` | 指定 `checkpoint.prefix` 后可选。默认 `auto`，优先分片，不支持时使用 MPIO。可指定 `mpio` 或 `subfiling` 强制选择。续算读取由断点头自动选择驱动。 |
| `restart.path` | 已完成的断点目录。保留原案例包与黏度，可更改进程数。停止步和时间均为绝对值。 |
| `run.mapping` | 默认 `automatic`，可选 `weighted_sfc` 或 `weighted_knapsack`。多层 `weighted_sfc` 保留 AMReX 空间填充曲线分段的顺序，避免各层独立按负载重排 rank。 |
| `run.mapping_weights` | 仅加权模式允许，依次为界面格、缓冲格、反射源和到达路线的额外成本，四个非负有限数，默认均为 1。 |

保存间隔需配合前缀使用。例如从 [UniformFlow](UniformFlow/) 的 `run.inputs` 开始，增加以下两行，保持最大步为 100。

```text
checkpoint.prefix = state
checkpoint.interval = 50
```

另存续算配置，将最大步改成 150，移除上面两行，增加 `restart.path = state_100`。把探针输出改成新的文件名。先用 `lbm3d --check-config` 加文件名核对元数据，再用 `lbm3d --config` 加文件名运行。分片内容在实际读入时校验。需要继续保存时可指定新前缀。请保留完整的断点目录，复制或迁移时一并带上所有分片。

#### 并行 HDF5

指定 `checkpoint.prefix` 后，每个断点目录的每层默认生成 `State.h5`，V2 索引位于文件内。分片模式还会生成配置和子文件，不能单独复制主文件。保留整个目录和原案例包。续算只需填写 `restart.path = state_100`，程序从头文件识别 HDF5 版本及驱动。HDF5 V1 可读，指定新前缀即可重存为 V2。独立 MPI-IO 断点需用 HF23 双格式程序和原案例包转存，指定新前缀和原断点步号，使用默认 HDF5 输出。

预检与正式启动按每层格宽检查松弛时间，并检查显式指定的最大粗步数按 2∶1 逐层换算后是否会使最细层的步号溢出。两种入口都检查断点前缀的父目录。检查首个计划周期断点和可确定的终步断点是否重名。续算从恢复步之后的下一个间隔整数倍开始检查。最大步数和模拟时间并用时取最早达到的限制，启用壁钟限制时终步可能提前。预检不逐个检查后续中间断点。每次实际保存时仍会独占创建目录，防止并发写入或覆盖已有断点。

**续算时保留探针数据**。启用了固定探针的完整断点内有一份 `ProbeSegments`，每行依次记录组名、粗步采样间隔、本段最后采样步、截至断点的有效字节数和带引号的 CSV 绝对路径。最后采样步为 0 表示本段还没有样本。只有带 `Complete` 的断点可用于恢复。

1. 保留各组原有的 CSV 文件。中断时若未发布，使用同名的 `.partial` 文件。
2. 对每组只保留清单指定的前缀字节，包含表头。旧进程可能已写入更多记录。文件短于该长度时不能确认该段完整。
3. 使用新的输出文件名从该断点续算。保持点表、字段顺序和间隔不变。拼接时只保留第一份表头，按绝对粗步号核对时间轴。CSV 文件不嵌入断点，拷贝算例时应一起保留。

默认自动检测，以下配置在支持分片的环境写入 Subfiling，其余环境写入 MPIO。显式指定 `checkpoint.hdf5_driver = subfiling` 时，环境不支持会报错。

```ini
checkpoint.prefix = state
checkpoint.interval = 100
```

分片模式要求 HDF5 启用 Subfiling，MPI 实际提供 `MPI_THREAD_MULTIPLE`。使用共享路径，保留原位置、主文件、全部子文件和配置文件。更换机器或迁移目录前，可在原位置从断点恢复，将停止步设为当前步，指定新的输出前缀和 `mpio` 驱动生成可独立搬移的普通 HDF5 断点目录。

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

[点表](UniformFlow/points.csv)首行固定为 `x,y,z`，每组 1 至 65,536 个点，每行一个物理坐标。各轴须满足下界 ≤ 坐标 < 上界，本例 x = 128 越界。采样取该点所在的最细有效格，未做空间插值。预检和启动均拒绝落在全固体格的点。切格返回该格流体的宏观量，近壁布点建议选择完整流体格。结果列名保留 `rho ux uy uz`。

每组输出须指向案例包外、已有目录下的新文件。正式运行独占创建 `.partial` 临时文件。写完后通过同目录硬链接发布，再移除临时文件，输出文件系统须支持硬链接。若运行中出现同名结果，发布失败并保留临时文件，不会覆盖已有结果。预检和启动时若发现已有结果、同名临时文件或路径冲突，会拒绝运行。并发作业请使用独立输出目录。

### 并行分块　追加到 preprocess.inputs

```ini
grid.max_block_size_cells = 32
grid.blocking_factors = 8 8 8
```

第一项为单块沿各轴的最大格数，接受一个公共值或依次填写 x、y、z 三个值，第二项为三轴分块对齐因子。基础层格数由 `grid.cell_counts` 决定。固定 STL 使用区域加密时，分块会影响聚类覆盖范围和固体内可移除的整块数量，细层格数可能随之变化。默认值分别为 `32` 和 `8 8 8`，发布模板显式列出。对齐因子必须为 2 的非负整数次幂，且同时整除对应方向的格数和单块最大格数。x 入口和出口所在块沿 x 至少需要两格。

## 4　报错示例

```text
run.inputs:2  fluid.kinematic_viscocity = 0.06 — did you mean fluid.kinematic_viscosity?
```

把第 2 行的键改为 `fluid.kinematic_viscosity`，再运行 `lbm3d --check-config run.inputs`。缺少必填项时按提示补齐。检查成功只说明本阶段的配置通过检查。
