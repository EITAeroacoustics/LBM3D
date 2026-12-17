# exaflow 配置参数

[返回使用手册](README.md) · [完整示例](UniformFlow/)

适用于 `--config` 和 `--check-config`。使用 UTF-8 文本，每行一个 `键 = 值`，`#` 后为注释。区分大小写，向量用空格分隔。文件路径相对启动目录解析，请使用不含空白、`#` 和 `=` 的路径。命令行只接受一个配置文件，不能追加参数覆盖。

## 1　定义工况　`preprocess.inputs`

修改这里的设置后重新生成案例包。以下示例为 x 向均匀来流，y、z 向周期。

```ini
# 案例与输出目录
case.type = uniform
package.directory = package

# 计算域与基础网格，按 x y z 排列
domain.lower_corner = 0 0 0
domain.upper_corner = 128 64 64
grid.cell_counts = 128 64 64

# 初始状态与边界参数独立
initial.density = 1.0
initial.velocity = 0.02 0 0

# x 低端进流，高端出流
boundary.x_min.type = velocity_inlet
boundary.x_min.velocity = 0.02 0 0

boundary.x_max.type = density_outlet
boundary.x_max.density = 1.0

# 同一轴的两个周期面必须成对设置
boundary.y_min.type = periodic
boundary.y_max.type = periodic

boundary.z_min.type = periodic
boundary.z_max.type = periodic
```

**填写规则**　坐标与速度依次填写 x、y、z 三个有限数值。各轴上界须大于下界，三个方向的格宽相等。物理量均为无量纲值。

**选择初始场**　所有案例都要填写域、网格、包目录和六面边界。只填写所选案例的专用键。预检会指出缺少的必填键和当前案例不使用的键。

标准前处理程序支持下表的六种案例。精简版支持 `uniform`、`fixed_stl` 和 `assembly`。使用精简版时，若预检提示需要 `LBM_BUILD_BENCHMARK_CASES=ON`，请切换到包含开发案例的前处理程序。求解器继续读取同一种 V23 案例包。

| `case.type` | 专用键 | 边界 |
| --- | --- | --- |
| `uniform` | `initial.density` 为正数，`initial.velocity` 为三分量速度 | 见下表 |
| `assembly` | 同 uniform，另需分层设置和逐体 `body.<名称>.region = stationary`、`body.<名称>.stl_file`，可选三分量平移 `body.<名称>.translation`。见[双 STL 示例](Assembly/README.md) | 同 fixed_stl |
| `fixed_stl` | 同 uniform，另需 STL 和分层设置 | x 周期或入口出口，y/z 可选周期、对称或远场 |
| `sphere_static` | 三分量 `initial.velocity`、球体 STL 和分层设置，可选尾流扰动 | 同 fixed_stl，y 和 z 可分别选择 |
| `tgv` | `initial.velocity_amplitude` 为有限的无量纲速度振幅 | 三轴均为 `periodic` |
| `square_duct` | `force.density_y` 为有限正的无量纲 y 向体积力密度，初态为静止、密度 1 | y 为 `periodic`，x 和 z 为 `no_slip_wall` |

### 六面边界

#### 单层均匀流的独立面值

`case.type = uniform` 且不加密时，按上例逐面配置。初始流场与面值各自独立。六面独立状态采用 V23 Header 布局。只要有开放面，`force.density_x` 就必须为零或省略。

**[算例包升级与 EB2 说明](README.md#升级旧算例包)**　前处理和求解程序必须配套使用。所有算例统一为 V23，旧包均须[重新前处理](README.md#第一次运行)。`Header`、`Manifest`、`Complete` 的版本须一致，固定几何还会校验 `EbWork` 分区代价表。请完整复制整个目录。更改运行步数、黏度或求解进程数可以复用同一个 V23 包。

`boundary.<面>.type` 必须写齐六项。面名为 `x_min`、`x_max`、`y_min`、`y_max`、`z_min`、`z_max`。每个面的参数紧跟其类型，只填写下表要求的字段。即使两面数值相同，也要分别填写。

| 类型 | 物理条件 | 同一面必填的其他参数 |
| --- | --- | --- |
| `periodic` | 与同轴另一面周期连接 | 无 |
| `symmetry` | 流场镜面对称 | 无 |
| `no_slip_wall` | 静止无滑移壁面，采用半格回弹 | 无 |
| `slip_wall` | 不可穿透、切向自由滑移的固定平面 | 无 |
| `velocity_inlet` | 给定入口速度 | `velocity` |
| `density_outlet` | 固定出口密度 | `density` |
| `far_field` | 对来自域外的缺失方向按给定状态重构 | `density` 和 `velocity` |

`slip_wall` 和 `symmetry` 共用镜面反射算法。前者代表完全滑移壁面，后者代表对称截面。当前不支持有限滑移长度、移动壁面或可变形自由表面。

- 周期面必须成对。程序推导周期方向，无需填写 `geometry.is_periodic`。
- 入口、出口允许沿任一轴设置，但所有入口和出口须在同一轴上。可配成入口与出口、入口与远场、出口与远场，顺序可反转。其余轴可用成对周期，或分别选择壁面、对称、远场。允许六面全远场。
- 入口或出口所在轴至少 3 格，触及该面的网格块沿法向至少 2 格。远场所在轴至少 2 格。密度须有限且为正，入口和远场速度模须小于 0.3。速度入口按全局坐标检查方向。低端面的法向轴分量取正，高端面取负，例如 `y_max` 可填 `0.004 -0.02 0.001`。非零纯切向速度和背离流域的速度均被拒绝，静止测试可填 `0 0 0`。这一规则同样适用于继承初态的入口，不约束远场的方向。速度模检查不保证演化过程满足 Ma < 0.3。
- 远场可能产生反射。不同远场相交时，共同缺失的斜向分布取两面重构值的算术平均。新组合需按工况检查质量变化、边界距离和物理结果。

例如，保留上例的 x、y 两对面，将 z 方向改为下方无滑移、上方自由滑移，替换原有两行即可。

```ini
boundary.z_min.type = no_slip_wall
boundary.z_max.type = slip_wall
```

若要将速度入口改为远场，保留 x 高端密度出口，用以下三行替换 x 低端的两行。

```ini
boundary.x_min.type = far_field
boundary.x_min.density = 1.0
boundary.x_min.velocity = 0.02 0 0
```

#### 共用参考状态与固定几何

固定 STL 和球体也按面填写参数。当前固定几何使用一个开放边界参考状态。入口和所有远场须填写相同的三分量速度，出口和所有远场须填写相同的正密度。预检拒绝缺项和不一致的面值。初始速度独立设置。

**非轴向来流**　以下示例从静止启动。可用这段配置替换 [FixedSTL/external.inputs](FixedSTL/external.inputs) 中从 `initial.velocity` 开始的边界设置。非零入口速度须指向域内。

```ini
initial.velocity = 0 0 0
boundary.x_min.type = velocity_inlet
boundary.x_min.velocity = 0.02 0.004 -0.002
boundary.x_max.type = density_outlet
boundary.x_max.density = 1
boundary.y_min.type = far_field
boundary.y_min.velocity = 0.02 0.004 -0.002
boundary.y_min.density = 1
boundary.y_max.type = far_field
boundary.y_max.velocity = 0.02 0.004 -0.002
boundary.y_max.density = 1
boundary.z_min.type = far_field
boundary.z_min.velocity = 0.02 0.004 -0.002
boundary.z_min.density = 1
boundary.z_max.type = far_field
boundary.z_max.velocity = 0.02 0.004 -0.002
boundary.z_max.density = 1
```

带海绵的镜面对称面要求来流在其法向的分量为零。例如 y 方向有来流时，侧面可选择成对远场或周期。单层独立面值模式下每个入口和远场单独填写速度，允许任一轴的入口带切向分量。

| 同轴低端 | 同轴高端 | 适用范围 |
| --- | --- | --- |
| `periodic` | `periodic` | 任一轴，须成对 |
| `velocity_inlet` | `density_outlet` | 仅 x，入口取 `boundary.x_min.velocity`，出口取 `boundary.x_max.density` |
| `far_field` | `far_field` | 仅 y、z，共用状态下不能替代 x 入口 |
| `symmetry` 或 `slip_wall` | `symmetry` 或 `slip_wall` | 镜面反射，可在同一轴混用这两个名称，不支持有限滑移长度 |
| `no_slip_wall` | `no_slip_wall` | 仅单层均匀流可设静止无滑移壁面，固定几何的域外边界不可选 |

[小球模板](RefinedSphere3D/preprocess.inputs)演示了三种配对。预检保留原输入名，`# effective boundaries` 显示实际类型。理想自由滑移在包和求解日志中记为 `symmetry`。同轴一端无滑移、另一端远场的组合暂不支持。

x 轴入口出口组合分别填 `boundary.x_min.type = velocity_inlet` 和 `boundary.x_max.type = density_outlet`。

- x 采用入口和出口时，x 至少 3 格，y、z 各自可选周期、对称或远场。每个远场轴至少 2 格。开放面不能与非零体积力组合。仅单层 uniform 接受可选的 x 向体积力密度 `force.density_x`，默认 0。
- 初始密度和边界参考密度均须为有限正数。每个远场均须单独填写密度和速度。
- 启用开放面时，参考速度矢量的模须小于 0.3，三个分量共同计入。按本程序的无量纲约定，参考 Ma = √3 × 速度模。例如速度模 0.20 可通过输入检查，参考 Ma 约为 0.346，已超过项目目标 0.3。运行中仍需关注局部速度。

### 固定几何和局部分层

- `surface.stl_file` 指向与域同坐标系的标准二进制 STL。要求单个闭合、外向、无自交、属数为零的固体。凸体和非凸体共用 EB2。可选 `surface.eb_subdivisions` 取 2、4 或 8，默认 4。预检会重建最细层几何并核验输运支撑和闭合，可能耗时较长。更换 STL 或修改加密设置后须写新包。
- `surface.eb_wall_guard = 1` 为固定 STL 写入额外的 EB2 正性约束，默认 0。启用后须生成新包并用配套求解器运行。当前生产路径限制反射出发值并检查 AA 编码读回，不会开启曲面壁面函数。
- `surface.eb_wall_sampling = 1` 为固定 STL 预计算 EB2 可见采样和有符号响应表。默认 0，启用时同时指定 `surface.eb_wall_guard = 1` 并重新生成案例包。求解器按包在最细层碰撞前计算 Spalding 目标，默认沿用 resolved。带采样的旧开发包须重新生成，当前使用 V23 块尾码 05。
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

在案例目录运行 `exaflow_preprocess --check-config preprocess.inputs`。`REGIONS` 显示请求格数，`# refinement` 显示最终的网格间距 `dx`、块数 `blocks` 和格数 `cells`。开启固体粗化时，`SOLID_COARSEN` 还会报告各层移除块数和格数。零块表示没有可安全移除的完整块。预检不写包或布局文件。正式生成使用 `exaflow_preprocess --config preprocess.inputs`。

无 STL 的矩形补丁会保留向外取整后的覆盖范围，边缘块可能小于常规对齐尺寸。固定 STL 的区域允许 AMReX 根据分块扩大覆盖。粗化可能增加内部粗细层界面，建议比较实际推进时间和显存，再决定是否开启。做开关对照时请使用不同的包目录和布局输出文件。

固定 STL 区域模式可加 `refinement.layout_output = actual.txt`，把最终分块导出到已有目录。请留出 `actual.txt` 和 `actual.txt.partial` 两个新文件名，均须位于包目录之外，也不能占用包所需的父目录。例如，`package.directory = out/package` 时，可以把布局写到当前目录的 `actual.txt`，不能写到 `out`。前处理独占写入暂存文件，完整写入后才发布正式文件。遇到同名文件或中断遗留的暂存文件，请使用新名称。布局文件只记录分块，案例包仍以 `Complete` 为完成标志。

复用时保持几何、基础网格和算域一致，更换包目录，将全部 `refinement.*` 项替换为以下两行。

```ini
refinement.mode = layout
refinement.layout_file = actual.txt
```

格式见 [layout.txt](FixedSTL/layout.txt)。文件头含版本、总层数及总块数。每行依次填层号、该层三个全局下界索引和三个全局上界索引，索引从零开始且上界不含。L0 必须完整覆盖算域。细层每个块的下界和不含端点的上界都须为偶数。将细块索引除以 2 并向六面各扩两格后，整个区域须落在父层有效块的并集内。父层内部的空洞也会触发预检错误。精确布局保留块顺序和范围，MPI rank 数可以变化。

求解时只读取案例包，无需再次提供布局。

## 2　设置求解　`run.inputs`

先从最小求解配置开始。运动黏度使用无量纲值，步号为绝对粗步号。

```ini
package.directory = package
fluid.kinematic_viscosity = 0.06
run.max_steps = 100
```

未指定 `restart.path` 时，从包内初态第 0 步开始。改变黏度后可复用原包重新开始，精确续算须保持黏度和模型一致。按雷诺数设置时，使用同一无量纲体系下的参考速度 U 和参考长度 L 计算 ν = UL/Re。

### 模型和载荷

| 壁面模型 | 前处理条件 | 求解条件 |
| --- | --- | --- |
| `resolved`（默认） | 按工况选择 | 默认 laminar，可选 smagorinsky |
| `spalding`（试验） | 单层平壁通道，x/z 周期，y 两侧无滑移 | smagorinsky，正系数，可设 `wall.sample_layer` |
| `eb_spalding`（试验） | 分层固定 STL，开启 `surface.eb_wall_guard` 与 `surface.eb_wall_sampling`，重新写包 | smagorinsky，正系数，不填 `wall.sample_layer` |

模型支持取决于实际安装版本。请使用随程序提供的模板。正 Smagorinsky 系数不能与 Type II 海绵同时启用。

固定 STL 的 `loads.interval_steps` 以粗步计，正整数启用周期载荷日志，0 关闭。

缺省采用 `turbulence.model = laminar` 和 `wall.model = resolved`，只使用分子黏度。能否视为 DNS 取决于空间和时间分辨率。启用局部 Smagorinsky LES 时，在求解输入中增加以下设置。

```text
turbulence.model = smagorinsky
turbulence.cs = 0.10
wall.model = resolved
```

选择 `smagorinsky` 时必须填写 `turbulence.cs`，选择 `laminar` 时请删除这一行。系数须有限、非负，且 18 倍系数平方可表示。0.10 为试验值。零值沿用分子碰撞路径，断点仍记录模型及系数。续算时请保留原来的模型、系数和壁面设置。原来使用零系数的 Smagorinsky 断点仍须填写 `turbulence.model = smagorinsky` 和 `turbulence.cs = 0`。

只有平壁 `spalding` 接受 `wall.sample_layer`。切回默认设置时，删除该项和 `turbulence.cs`，将两个模型分别设为 `laminar` 和 `resolved`，也可以省略两个模型键。模型选项可用 `exaflow --check-config run.inputs` 预检。

[平壁 WMLES 试验模板](ChannelWMLES/)使用单层 uniform，x/z 周期，y 两侧为静止 no_slip_wall。可在前处理文件指定有限的 `force.density_x`，缺省为零。改变体积力需要重新写包。求解文件保留上面的正 Smagorinsky 系数，将壁面部分替换为

```text
wall.model = spalding
wall.sample_layer = 1
```

`wall.sample_layer` 从每面壁向内数，第一层中心距壁半格，第 L 层距壁 (L−0.5)h。仅 spalding 接受此参数，缺省 1，必须是正整数且不得超过 y 向格数的一半。两面使用同一层号。旧态采样包含半步体积力修正，壁面常数 κ=0.4、B=5.5。层号、模型和系数必须与断点一致。该选项处于物理验证阶段，暂不支持固定 STL、曲面、粗细层、侧壁交线或海绵。

固定分层 STL 使用实验性曲面反馈时，先按上文打开正性约束和可见采样并重新前处理。求解输入使用以下组合，省略 `wall.sample_layer`。采样距离逐片取自案例包。断点续算要求壁面模型和系数一致。

当前曲面反馈为 v2。请重新生成采样包并从初态启动，旧版曲面反馈断点无法续算。指定 `loads.interval_steps = 1` 可逐粗步输出载荷，并记录每个粗步最后一个细子步的限幅统计。下例系数用于短程验证。

CPU 前处理会将极小面片的接触权重写入 V23 案例包。已有 V23 包仍使用原权重。要应用修正，请重新写包并从初态运行。若要从原断点续算，请保留并使用原包，确保 EB2 几何标识一致。

```text
turbulence.model = smagorinsky
turbulence.cs = 0.16
wall.model = eb_spalding
```

### 验证组件专用计时

T16 验证版单层计时单独填写 `run.benchmark = t16`、`package.directory`、`fluid.kinematic_viscosity`，可选 `run.max_steps = 60`。仅允许默认的 `turbulence.model = laminar` 和 `wall.model = resolved`，禁止其他求解项。预热 10 步后计时 50 步，不写求解配置副本或任何场、探针与断点。请保留原始输入和标准输出。

### 停止条件

**停止条件至少启用一项。** 多项并用时，首次检测到任一条件满足即结束。分层计算的步数和采样间隔均按基础网格计。预检还会检查最细层步数能否表示目标时间。四层网格每粗步需 8 个最细步，最多可到第 268435455 粗步。若仿真时间超出可达范围，请降低目标时间，或提供更早、可达的 `run.max_steps`。仅设置墙钟时长时，仍受步数上限保护。

| 参数 | 含义 | 取值 |
| --- | --- | --- |
| `run.max_steps` | 最大推进步数 | 非负整数，0 仅初始化 |
| `run.stop_simulation_time` | 模拟终止时间 | 有限正数，无量纲。完成整步后达到或越过该值即停止 |
| `run.wall_time_limit_seconds` | 推进阶段耗时上限 | 有限非负数，单位秒。默认 0，关闭 |

壁钟计时从初始化完成后开始，在本段的第 1 步及绝对步号为 4 的整数倍时检查。提交集群作业时，为初始化、检查间隔和末态输出预留时间。

## 3　按需添加

### 先安排好输出目录

启动前先创建输出目录，再用 `exaflow --check-config run.inputs` 检查。预检与正式运行使用同一份文件清单。以下名称均须与输入、其他输出及本次可能写出的断点目录错开。

| 配置示例 | 需留出的文件或目录 |
| --- | --- |
| `probe.centerline.output_file = out/probes.csv` | `out/probes.csv` 和 `out/probes.csv.partial` |
| `plane.output_file = out/section.csv` | `out/section.csv` 和 `out/section.csv.partial` |
| `volume.output_file = out/flow.xdmf` | `out/flow.xdmf`、`out/flow.xdmf.tmp` 和 `out/flow.h5`。指定 `.h5` 也会使用这三个名称 |
| `checkpoint.prefix = out/state` | 按保存步号生成目录，例如第 100 步的 `out/state_100` |

多组探针可以共用点表，每组须使用独立的输出名。相对路径从启动程序的工作目录计算。目录软链接指向同一位置也会判为冲突。路径中经过的目录都须存在，例如 `missing/../out.csv` 会因 `missing` 不存在而被拒绝。预检不会预留文件，多个作业请使用各自的目录。

**请在输入目录之外启动求解。** 程序会在工作目录写入本次生效的配置。请把工作目录、输出文件、暂存文件和新断点放在 `package.directory` 和 `restart.path` 及其子目录之外。比如从 `state_100` 续算时，在上级目录启动，指定 `restart.path = state_100`、`checkpoint.prefix = next`。不要把新前缀写成 `state_100/next`。

如果某层断点目录（如 `AA_0`）通过软链接迁移到另一块盘，请从独立的结果目录启动，在那里设置诊断文件和新断点前缀。若工作目录是链接指向的目录或其子目录，预检和正式运行都会在创建生效配置前退出。请切换工作目录，并按新位置调整配置中的相对路径。

### 单层终态截面　追加到 run.inputs

以下三项同时填写或全部省略。轴名为小写 x、y 或 z，格索引从 0 到该轴格数减 1。输出文件名以 `.csv` 结尾，位于案例包之外的已有目录，须使用新文件名。表头为 `i,j,k,rho,ux,uy,uz`。方管模板在 y 轴第一个格心输出 x-z 截面。

截面 CSV 先独占创建同目录的 `.csv.partial` 文件。写完后通过硬链接发布，需要文件系统支持硬链接。若正式文件名已被其他作业占用，发布失败并保留临时文件。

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

扩展名 `.h5` 和 `.xdmf` 都生成一对同名文件。请在案例包外已有目录选用新名称，同名 `.xdmf.tmp` 也须空出。写完后通过同目录硬链接发布 `.xdmf`，遇到同名文件会停止。若写入中断，单独留下的 `.h5` 或 `.xdmf.tmp` 都不能视为完整结果。请先确认写入作业已经结束，重新运行时另选文件名。将文件成对移动，在 ParaView 打开 `.xdmf` 并选择 XDMF 3 读取器。截面密度与速度选 Cell Data，表面密度也选 Cell Data，每个面元的 rho 为质心处直接重构值。旧文件按原有 Point Data 读取，两种结果不能直接按行拼接。科学输出与下节的续算配置相互独立。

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
| `checkpoint.prefix` | 输出目录前缀，例如 `state`。启用后在终态写 `state_步号`，父目录须已存在并位于案例包外，同名目录受保护。 |
| `checkpoint.interval` | 可选正整数，额外按基础网格步数间隔保存。 |
| `checkpoint.hdf5_driver` | 指定 `checkpoint.prefix` 后可选。默认 `auto`，优先分片，不支持时使用 MPIO。可指定 `mpio` 或 `subfiling` 强制选择。续算读取由断点头自动选择驱动。 |
| `restart.path` | 已完成的断点目录。保留原案例包与黏度，可更改进程数。停止步和时间均为绝对值。 |
| `run.mapping` | 默认 `automatic`，可选 `weighted_sfc` 或 `weighted_knapsack`。多层 `weighted_sfc` 保留 AMReX 空间填充曲线分段的顺序，避免各层独立按负载重排 rank。 |
| `run.mapping_weights` | 仅加权模式允许，依次为界面格、缓冲格、反射源和到达路线的额外成本，四个非负有限数，默认均为 1。 |
| `run.population_budget_mib` | 可选正整数，每个 rank 的 AA 分布函数存储上限，单位 MiB。按分区结果累计所有层和每块的 ghost。超限时预检和求解均拒绝运行。省略时不检查。需另留 Halo、几何、诊断和运行库空间。 |

**断点和诊断输出必须使用不同路径。** 例如 `checkpoint.prefix = state` 且终步为 100 时，探针文件不能也叫 `state_100`。可改用 `centerline.csv`。程序会解析相对路径和目录别名，检查已计划的诊断文件与所有可达周期断点、终态断点及可能的壁钟停止步是否同名。续算时按恢复步号计算。

保存间隔需配合前缀使用。例如从 [UniformFlow](UniformFlow/) 的 `run.inputs` 开始，增加以下两行，保持最大步为 100。

```text
checkpoint.prefix = state
checkpoint.interval = 50
```

首段完成后使用 [restart.inputs](UniformFlow/restart.inputs)，从第 100 步续算至第 150 步。该文件已更换探针输出名和断点前缀。先用 `exaflow --check-config` 加文件名核对元数据，再用 `exaflow --config` 加文件名运行。预检逐层检查 `AA_<层号>/State.h5` 是否存在且非空，用断点的实际 HDF5 驱动打开档案，核对 AA 类型、长度下限和内置索引长度。Subfiling 通过原驱动访问关联文件。遇到缺层请恢复完整目录再预检，不要新建空文件。各块内容及校验和在实际续算读入时检查。需要继续保存时可指定新前缀。请保留完整的断点目录，复制或迁移时一并带上所有分片。

#### 并行 HDF5

指定 `checkpoint.prefix` 后，每个断点目录的每层默认生成 `State.h5`，V2 索引位于文件内。分片模式还会生成配置和子文件，不能单独复制主文件。保留整个目录和原案例包。续算只需填写 `restart.path = state_100`，程序从头文件识别 HDF5 版本及驱动。只接受 HDF5 V2 断点。V1 需使用原程序续算，或用能读 V1 并写 V2 的旧程序转存后核对数值标识。独立 MPI-IO 断点需用 HF23 双格式程序和原案例包转存，指定新前缀和原断点步号，使用默认 HDF5 输出。

**历史分层断点。** 分层精确续算要求断点头包含 `coarse_fine=chen2006_v1`，且模型、精度和案例包等与原计算一致。旧断点缺少该标识时，即使原程序使用了 Chen 2006，也无法只凭文件证明这一点。请保留原程序继续计算，或删除配置中的 `restart.path` 并使用新的输出名从重新生成的算例包开始。不要手工修改断点头。转换 HDF5 容器不会补充算法来源。单层断点不要求该标识。

预检与正式启动按每层格宽检查松弛时间，并检查显式指定的最大粗步数按 2∶1 逐层换算后是否会使最细层的步号溢出。两种入口都检查断点前缀的父目录。检查首个计划周期断点和可确定的终步断点是否重名。续算从恢复步之后的下一个间隔整数倍开始检查。最大步数和模拟时间并用时取最早达到的限制，启用壁钟限制时终步可能提前。对于磁盘上已经存在的目录，预检不会逐个探测后续中间步。每次实际保存时仍会独占创建目录，防止并发写入或覆盖已有断点。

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

### 资源统计　前处理和求解均可选

普通求解预检和正式运行的 `# storage` 行给出分区后最大的单进程 AA 存储字节数、对应进程，以及初始化时单层四分量宏观场的最大主机暂存量。续算跳过初始宏观场，故该项为 0。两项可能对应不同进程。即使没有设置 `run.population_budget_mib`，也会显示估算。该上限仍只约束 AA 及 ghost。

使用 `--config` 求解时，GPU 默认内存池按需增长，通常无需设置初始预留量。运行记录中的 `# gpu_arena initial_bytes=0` 表示负责写日志的进程未请求初始预留，程序仍会使用显存。各进程实际保留量可查看 `LBM_RESOURCE` 中的 `arena_reserved_bytes`。若部署环境已通过 AMReX 设置了预留量，正常求解会沿用该设置。管理员可通过 `AMREX_THE_ARENA_INIT_SIZE` 指定字节数，AMReX 参数表中的 `amrex.the_arena_init_size` 优先。预检和 T16 统一请求 0。预留量与 AA 字节上限是两项独立设置，均不限制整卡用量。

需要排查内存或慢阶段时，在对应的输入文件添加一行。

```ini
log.resource_usage = 1
```

默认关闭。可用 0 显式关闭。T16 纯计时配置请省略此键。

- `LBM_LAYOUT` 按层和实际进程显示有效区格数、子步数、累计 AA 字节数和每粗步累计格点更新量。后者按各层实际格数乘 1、2、4、8 等子步数累加，包括会被细层覆盖的父格。
- `LBM_LOAD` 汇总无格点任务的进程数、更新量最多的进程，以及更新量和 AA 存储的最大值与均值之比。比值 1 表示该项均衡。诊断时还要考虑跨层通信和边界工作的分布。
- `LBM_STORAGE rank=…` 仅在正式求解初始化后列出各进程、各层的实际 AA、海绵、Halo 缓冲、层间暂存场、层间通信缓冲及奇数步边界链接数和字节。接口记在父层，设备缓冲与主机页锁定缓冲分列。所列为有效存储量，不含全部索引、几何和分配器开销，不能再与内存池数值相加。
- 固定 STL 求解可比较 `surface_read`、`before_ibm`、`ibm_plan` 三个时点的内存池变化。断点日志 `LBM_HDF5` 的 `max_batch_bytes` 是单批传输上限内的实测值，`max_block_bytes` 是最大整块载荷。一个大块可以跨多批，规划主机和设备空间时要另计整块打包。
- `LBM_RESOURCE` 按进程记录阶段耗时及累计主机峰值 `peak_rss_kib`。CPU 前处理记录几何准备、按需粗化和重建、输运审计及写包等阶段。求解按需记录初始化或恢复、运行、断点、科学场帧及末态输出。
- `device_used_bytes` 是当前设备在采样时刻的使用量，可能包含其他进程。`peak_fab_bytes` 是 AMReX 场分配累计高水位。支持查询时还会显示默认内存池和页锁定内存池的在用量与保留量。这些字段不能相加推算整卡峰值。
- `run` 包含步内输出，`package_build_write` 包含几何处理和写入。嵌套阶段不要重复相加。记录使用已有阶段边界，不额外同步 GPU。正式性能比较请关闭该选项。

### 日志与探针　追加到 run.inputs

```ini
log.progress_interval_steps = 20
log.metrics_interval_steps = 10
log.field_summary = 0

probe.groups = centerline
probe.centerline.points_file = points.csv
probe.centerline.output_file = centerline.csv
probe.centerline.fields = density velocity_x velocity_y velocity_z
probe.centerline.interval_steps = 10
```

单层计算可设置 `log.field_summary = 1` 输出末态紧凑统计量和位置哈希，用于跨分区对照。默认关闭，不写整场数据。分层计算和纯推进计时不接受该诊断。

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

把第 2 行的键改为 `fluid.kinematic_viscosity`，再运行 `exaflow --check-config run.inputs`。缺少必填项时按提示补齐。检查成功只说明本阶段的配置通过检查。
