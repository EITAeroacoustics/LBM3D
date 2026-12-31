# exaflow 配置参数

[使用手册](README.md) · [模型和载荷](#模型和载荷) · [固定曲壁](#固定曲壁-wmles) · [分区](#断点与分区) · [探针](#分组探针插值) · [完整示例](UniformFlow/)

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

标准前处理程序支持下表的七种案例。精简版支持 `uniform`、`fixed_stl` 和 `assembly`。使用精简版时，若预检提示需要 `LBM_BUILD_BENCHMARK_CASES=ON`，请切换到包含开发案例的前处理程序。求解器继续读取同一种 V25 案例包。

| `case.type` | 专用键 | 边界 |
| --- | --- | --- |
| `uniform` | `initial.density` 为正数，`initial.velocity` 为三分量速度 | 见下表 |
| `assembly` | 同 uniform，另需分层设置和逐体 `body.<名称>.region = stationary`、`body.<名称>.stl_file`，可选三分量平移 `body.<名称>.translation`。见[双 STL 示例](Assembly/README.md) | 同 fixed_stl |
| `fixed_stl` | 同 uniform，另需 STL 和分层设置 | x 周期或入口出口，y/z 可选周期、对称或远场 |
| `sphere_static` | 三分量 `initial.velocity`、球体 STL 和分层设置，可选尾流扰动 | 同 fixed_stl，y 和 z 可分别选择 |
| `tgv` | `initial.velocity_amplitude` 为有限的无量纲速度振幅 | 三轴均为 `periodic` |
| `channel_wmles` | [三维扰动通道](#三维扰动通道)，单层，正的 x 向驱动力 | x、z 周期，y 两侧为 `no_slip_wall` |
| `square_duct` | `force.density_y` 为有限正的无量纲 y 向体积力密度，初态为静止、密度 1 | y 为 `periodic`，x 和 z 为 `no_slip_wall` |

### 六面边界

#### 单层均匀流的独立面值

`case.type = uniform` 且不加密时，按上例逐面配置。初始流场与面值各自独立。六面独立状态采用 V25 Header 布局。只要有开放面，`force.density_x` 就必须为零或省略。

**[算例包升级与 EB2 说明](README.md#升级旧算例包)**　前处理和求解程序必须配套使用。标准构建默认写出 V25 MPIO 算例包。试用 VisMF 包的版本标识见[升级旧算例包](README.md#升级旧算例包)。所有旧包均须[重新前处理](README.md#第一次运行)。`Header`、`Manifest`、`Complete` 的版本须一致，固定几何还会校验 `EbWork` 分区代价表。完整的 MPIO 包可整目录复制。更改运行步数、黏度或求解进程数可以复用同一个 V25 包。

`boundary.<面>.type` 必须写齐六项。面名为 `x_min`、`x_max`、`y_min`、`y_max`、`z_min`、`z_max`。每个面的参数紧跟其类型，只填写下表要求的字段。即使两面数值相同，也要分别填写。

| 类型 | 物理条件 | 同一面必填的其他参数 |
| --- | --- | --- |
| `periodic` | 与同轴另一面周期连接 | 无 |
| `symmetry` | 流场镜面对称 | 无 |
| `no_slip_wall` | 静止无滑移壁面，采用半格回弹 | 无 |
| `slip_wall` | 不可穿透、切向自由滑移的固定平面 | 无 |
| `velocity_inlet` | 局部正则化定速度入口 | `velocity` |
| `density_outlet` | 配矩修正定压力出口，给定目标密度 | `density` |
| `far_field` | 对来自域外的缺失方向按给定状态重构 | `density` 和 `velocity` |

速度入口和定压力出口各有一种实现。格子单位下 `p = ρ/3`，出口仍填密度，例如目标压力为 1/3 时填 `density = 1`。预检和运行记录中的 `local_regularized_velocity` 与 `moment_corrected_pressure` 用于识别算法，无需写入输入文件。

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

**非轴向来流**　以下示例从静止启动。可用这段配置替换 `FixedSTL/external.inputs` 中从 `initial.velocity` 开始的边界设置。非零入口速度须指向域内。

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

基准案例中的 `RefinedSphere3D/preprocess.inputs` 演示了三种配对。预检保留原输入名，`# effective boundaries` 显示实际类型。理想自由滑移在包和求解日志中记为 `symmetry`。同轴一端无滑移、另一端远场的组合暂不支持。

x 轴入口出口组合分别填 `boundary.x_min.type = velocity_inlet` 和 `boundary.x_max.type = density_outlet`。

- x 采用入口和出口时，x 至少 3 格，y、z 各自可选周期、对称或远场。每个远场轴至少 2 格。开放面不能与非零体积力组合。单层 uniform 可选 x 向体积力密度 `force.density_x`，默认 0。channel_wmles 要求该值为正。
- 初始密度和边界参考密度均须为有限正数。每个远场均须单独填写密度和速度。
- 启用开放面时，参考速度矢量的模须小于 0.3，三个分量共同计入。按本程序的无量纲约定，参考 Ma = √3 × 速度模。例如速度模 0.20 可通过输入检查，参考 Ma 约为 0.346，已超过项目目标 0.3。运行中仍需关注局部速度。

### 固定几何和局部分层

- `surface.stl_file` 指向与域同坐标系的标准二进制 STL。要求单个闭合、外向、无自交、属数为零的固体。凸体和非凸体共用 EB2。可选 `surface.eb_subdivisions` 取 2、4 或 8，默认 4。预检会重建最细层几何并核验输运支撑和闭合，可能耗时较长。更换 STL 或修改加密设置后须写新包。
- EB2 在最细层的每个方向继续细分。即使只加密局部区域，面片编号也按整个逻辑域计算。各轴子格数须在 `int` 范围内，三轴乘积须在有符号 64 位整数范围内。超限时须减少加密层级或细分数，并重新核对几何分辨率。
- 冻结的 LES 基线保留固定 STL 基础反射。曲壁模型复用普通 V25 包，前处理无需壁面函数开关。
- 单层不填加密项。固定 STL 必须分层，选择下文的区域模式或精确布局。全周期 uniform 和 tgv 支持区域模式，每层一个长方体。带体积力的方管不支持分层。
- sphere_static 可选 `initial.wake_perturbation_amplitude`，默认 0。正值时还须填写 `sphere.center` 的三个坐标和正数 `sphere.radius`，仅用于定位扰动，几何始终读取 STL。
- STL 案例启用缓冲需要 x 入口出口。各面厚度独立设置，允许开放面和法向参考速度为零的 y/z 镜面，周期面和无滑移面禁止启用。以 x 低端为例，`sponge.x_min.thickness_cells` 为 L0 格数，未指定时关闭。启用后可填 `sponge.x_min.maximum_strength`，默认 0.15。其余面使用 x_max、y_min、y_max、z_min、z_max。第一细层与缓冲区至少隔一粗格。

### 用物理坐标指定加密区域

在 `preprocess.inputs` 中填写。下面的区域适用于算域 [0,32)³、基础网格 32³ 的分层 TGV（`RefinedTGV/preprocess.inputs`）。

```ini
refinement.mode = regions
refinement.center.level = 1
refinement.center.lower_corner = 8 8 8
refinement.center.upper_corner = 24 24 24
```

- 将 `center` 换成有意义的名称，小写字母开头，后接小写字母、数字或下划线。每个区域写齐三项，顺序不限。角点按 x、y、z 填无量纲物理坐标，下界包含，上界不含。前处理向外对齐到父层格面。
- L0 为基础层。细层从 1 到 16 连续编号，最高层号加一为总层数。每层间距减半，固定 2:1。先定义父区，再给出嵌在其中的更细区域，四周至少留两父格。固定 STL 同层可填多个区域，取并集，实际分块可扩大。近场与尾流示例见 `RefinedSphere3D/preprocess.inputs`。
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

格式见 `FixedSTL/layout.txt`。文件头含版本、总层数及总块数。每行依次填层号、该层三个全局下界索引和三个全局上界索引，索引从零开始且上界不含。L0 必须完整覆盖算域。细层每个块的下界和不含端点的上界都须为偶数。将细块索引除以 2 并向六面各扩两格后，整个区域须落在父层有效块的并集内。父层内部的空洞也会触发预检错误。精确布局保留块顺序和范围，MPI rank 数可以变化。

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
| `spalding`（限定） | 单层平壁通道，x/z 周期，y 两侧无滑移 | smagorinsky，正系数，可设 `wall.sample_layer` |
| `eb_wmles`（限定） | 固定加密 EB2 单体、零体力、最细层无缓冲 | smagorinsky 正系数，`wall.law` 可选 spalding（默认）或 pge |

模型支持取决于实际安装版本。请使用随程序提供的模板。正 Smagorinsky 系数可以与 Type II 海绵联用，无需再指定求解开关。启用缓冲的 V25 包沿用前处理定义的厚度、强度和参考态。正强度格点使用分子松弛时间，既不计算涡黏度，也不施加 Guo 力。缓冲块内强度恰为零的格点、其他普通格点和细层仍采用原来的局部 LES。预检、生效配置和断点在这项组合下标明 `type_ii_tau=positive_molecular_v1`。请把缓冲布置在尾流和壁面关注区之外，检查交界处耗散变化的影响。平壁通道 `wall.model = spalding` 仍不支持海绵。

固定 STL 的 `loads.interval_steps` 以粗步计，正整数启用周期载荷日志，0 关闭。

固定 STL 默认采用普通 EB2 反射。可输出力、力矩、面元质心密度及 FW-H 固壁采样。普通反射预检不读取完整的 EB 输运块，正式启动时仍会检查块格式。

**旧研究配置迁移**　删除 `surface.eb_wall_sampling` 和 `surface.eb_wall_guard`，不要沿用 `wall.model = eb_spalding`。含 02 或 05 研究块的包和早于 V25 的包都要从原始 STL 在新目录中重新生成。选择普通反射或下述曲壁模型后，从新包初态启动。

缺省采用 `turbulence.model = laminar` 和 `wall.model = resolved`，只使用分子黏度。能否视为 DNS 取决于空间和时间分辨率。启用局部 Smagorinsky LES 时，在求解输入中增加以下设置。

```text
turbulence.model = smagorinsky
turbulence.cs = 0.10
wall.model = resolved
```

可选项 `turbulence.filter_width_ratio` 仅用于 Smagorinsky，默认 1，必须为有限正数。第 ℓ 层滤宽为该比值乘 hℓ。求解器使用 Cs 与比值的乘积，非零乘积的平方及其 18 倍须可表示。两个值分别记入非默认断点身份，即使乘积相同也不能互换续算。
这里的滤宽是模型长度尺度。主机在调用碰撞内核前合并系数，GPU 只从本格 19 个物理分布函数计算非平衡应力。改变比值会改变亚格子黏度，邻格访问范围、ghost 层数和 MPI 交换量保持不变。

选择 `smagorinsky` 时必须填写 `turbulence.cs`，选择 `laminar` 时请删除这一行。系数须有限、非负，且 18 倍系数平方可表示。0.10 为试验值。零值沿用分子碰撞路径，断点仍记录模型及系数。续算时请保留原来的模型、系数和壁面设置。原来使用零系数的 Smagorinsky 断点仍须填写 `turbulence.model = smagorinsky` 和 `turbulence.cs = 0`。

#### 预检与续算的模型核对

运行 `exaflow --check-config run.inputs`。普通求解的预检、启动日志和 `exaflow-solve-*.inputs` 生效记录会列出以下注释。预检本身不生成生效记录。纯推进计时省略这些注释。

- `# model_identity` 给出 ν 和模型身份。Smagorinsky 路径复用断点的版本、参数顺序和数值精度，包括默认滤宽比 1。层流断点也显式标为 laminar 和 resolved。缺少这些标记的断点不可续算。
- `# model_level` 按层给出无量纲格距 h 和分子松弛时间 `tau_molecular`。开启 Smagorinsky 后，`cs_delta_over_h` 等于 Cs 乘滤宽比。局部有效松弛时间还依赖当前格点的流动状态。
- 只有平壁 Spalding 报告 `sample_distance`，即采样格心到壁面的无量纲距离。曲壁模式通过 `WALL_SAMPLING` 报告实际距离范围，普通反射无此输出。

若报告 `Incompatible or incomplete checkpoint`，先对照本次预检与原生效记录中的 `# model_identity`。检查原断点 Header 中的 nu、cs、滤宽、壁面律和采样层。即使 `cs_delta_over_h` 相同，也要分别匹配两个输入。若决定改变求解参数，请去掉 `restart.path`，使用新输出前缀从原案例包初态开始。仅改变曲壁律、有效常数或目标采样高度时，可复用满足条件的 V25 包，但须从初态重算。改变几何、网格或海绵配置需重新前处理。模型身份相同仍需检查网格、边界、存储精度、层时钟和断点完整性。

#### 固定曲壁 WMLES

使用固定加密的 V25 单体包，最细层须含 EB2 面元，体力为零。允许在 L0 使用 Type II 海绵，须与第一层加密区至少间隔一个粗格。前处理无需额外的壁面模型开关。以下片段替换 `run.inputs` 中原有的模型设置。保留包目录、黏度和停止条件。示例系数只用于说明写法。

```ini
turbulence.model = smagorinsky
turbulence.cs = 0.16
wall.model = eb_wmles
wall.law = pge
```

- 省略 `wall.law` 或填 `spalding` 使用曲壁 Spalding。不要把平壁的 `wall.model = spalding` 用在曲壁上。
- `wall.sample_height_over_h` 是目标采样距离与最细格宽之比，默认 1，范围 (0, 2]。实际采样取连通的完整流体格，运行时核对 `WALL_SAMPLING` 中的距离范围。
- 两种曲壁律共用内层常数 `wall.spalding.kappa`、`wall.spalding.intercept`，默认 0.40、5.5。仅 `pge` 可另设 `wall.pge.kappa`、`wall.pge.intercept`，默认 0.41、5.0。移除平壁专用的 `wall.sample_layer`、`wall.reflection`、`wall.kappa` 和 `wall.intercept`。
- 需要面元输出时，设置正的 `log.wall_interval_steps` 和新的 `wall.output` 前缀，再预检完整配置。输出的面元状态取该粗步的最后一个细步，载荷日志按整个粗步平均。

#### 单层平壁通道

只有平壁 `spalding` 接受 `wall.sample_layer`。从通道模板切回默认层流时，从案例包初态运行，另选输出前缀，并按以下步骤修改求解配置。

1. 设置 `turbulence.model = laminar` 和 `wall.model = resolved`，也可省略这两个模型键。
2. 删除 `turbulence.cs`、`turbulence.filter_width_ratio`、`wall.sample_layer`、`wall.reflection`、`wall.kappa` 和 `wall.intercept`，即使它们取原模型的默认值。
3. 删除 `log.wall_interval_steps` 和 `log.planar_profile_interval_steps`，或将两项都设为 0。
4. 用 `exaflow --check-config run.inputs` 预检修改后的配置文件。

[平壁 WMLES 试验模板](ChannelWMLES/preprocess.inputs)使用单层 uniform，x/z 周期，y 两侧为静止 no_slip_wall。可在前处理文件指定有限的 `force.density_x`，缺省为零。改变体积力需要重新写包。求解文件保留上面的正 Smagorinsky 系数，将壁面部分替换为

```text
wall.model = spalding
wall.sample_layer = 1
```

`wall.sample_layer` 从每面壁向内数，第一层中心距壁半格，第 L 层距壁 (L−0.5)h。仅 spalding 接受此参数，缺省 1，必须是正整数且不得超过 y 向格数的一半。两面使用同一层号。旧态采样包含半步体积力修正，壁面常数默认 κ=0.4、B=5.5。层号、模型和系数必须与断点一致。该选项仅在指定通道条件下签收，暂不支持固定 STL、曲面、粗细层、侧壁交线或海绵。

平壁 `wall.model = spalding` 可显式设置 `wall.reflection = shifted_centered`，采用切向位移和格面插值。沿对应切向按 1/4、1/2、1/4 插值剪切分量，系数由两次线性平均得到。仅用于单层光滑平壁通道，x/z 周期、y 两面无滑移。其他壁面请删除该键。省略或指定 `same_cell` 均沿用原同格算法。格面插值已在固定驱动、单层光滑平壁通道的 H48/L7 与 H35/L4 工况限定签收。平均速度剖面分别限 L7～24 与 L4～18。首格与短波分辨能力不在签收范围内。见[通道复核步骤](ChannelWMLES/README.md)。

平壁断点必须记录 `reflection=same_cell_v1` 或 `reflection=shifted_centered_v1`。切换反射方式或缺少显式身份时，从新案例包初态重新计算，勿修改断点头。

平壁 Spalding 可在 `run.inputs` 指定 `wall.kappa` 和 `wall.intercept`，分别是无量纲 κ 和 B。κ 必须为正，指数因子和斜率须可表示。不收敛会报告采样位置。关闭壁面函数时删除这两项。求解参数变化可复用原几何包，需从初态重新求解。省略和显式指定默认值可互相续算。

### 验证组件专用计时

T16 单层计时使用验证版求解器。填写 `run.benchmark = t16`、`package.directory` 和 `fluid.kinematic_viscosity`。`run.max_steps` 可省略，填写时只能为 30。仅允许默认模型 `turbulence.model = laminar` 和 `wall.model = resolved`，请省略其他求解项。

前 10 步预热，第 11 至 30 步计时。请保留原始输入和标准输出，程序不写求解配置副本、场、探针或断点。

### 停止条件

**停止条件至少启用一项。** 多项并用时，首次检测到任一条件满足即结束。分层计算的步数和采样间隔均按基础网格计。预检还会检查最细层步数能否表示目标时间。四层网格每粗步需 8 个最细步，最多可到第 268435455 粗步。若仿真时间超出可达范围，请降低目标时间，或提供更早、可达的 `run.max_steps`。仅设置墙钟时长时，恢复点必须还可推进一个完整粗步。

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
| `plane.output = out/section` | `out/section.h5`、`out/section.xdmf` 和暂存文件 `out/section.xdmf.tmp` |
| `volume.output = out/flow` | `out/flow.h5`、`out/flow.xdmf` 和暂存文件 `out/flow.xdmf.tmp` |
| `checkpoint.prefix = out/state` | 按保存步号生成目录，例如第 100 步的 `out/state_100` |

多组探针可以共用点表，每组须使用独立的输出名。相对路径从启动程序的工作目录计算。目录软链接指向同一位置也会判为冲突。路径中经过的目录都须存在，例如 `missing/../out.csv` 会因 `missing` 不存在而被拒绝。预检不会预留文件，多个作业请使用各自的目录。

**请在输入目录之外启动求解。** 程序会在工作目录写入本次生效的配置。请把工作目录、输出文件、暂存文件和新断点放在 `package.directory` 和 `restart.path` 及其子目录之外。比如从 `state_100` 续算时，在上级目录启动，指定 `restart.path = state_100`、`checkpoint.prefix = next`。不要把新前缀写成 `state_100/next`。

如果某层断点目录（如 `AA_0`）通过软链接迁移到另一块盘，请从独立的结果目录启动，在那里设置诊断文件和新断点前缀。若工作目录是链接指向的目录或其子目录，预检和正式运行都会在创建生效配置前退出。请切换工作目录，并按新位置调整配置中的相对路径。

### 单层终态截面　追加到 run.inputs

以下三项同时填写或全部省略。轴名为小写 x、y 或 z，格索引从 0 到该轴格数减 1。方管模板在 y 轴第一个格心输出 x-z 截面。`plane.output` 填不带扩展名的路径前缀，生成 `sample_plane.h5` 和 `sample_plane.xdmf`。

```ini
plane.output = sample_plane
plane.axis = y
plane.cell_index = 0
```

### Parallel HDF5 终态体场、截面与 EB2 表面

使用启用并行 HDF5 的求解器。在五层小球案例的 run.inputs 中可追加以下设置。各项可以独立选用。三维体场默认关闭，显式请求后默认只写终态。

```ini
plane.output = center_y
plane.axis = y
plane.position = 96
plane2.output = center_z
plane2.axis = z
plane2.position = 96
surface.output = surface
volume.output = volume
```

单层可用上一节的 `cell_index`。分层用物理坐标 `position`，取包含该位置的最细网格格心，不能同时指定索引。截面仍按各层实际格宽输出。表面要求含 EB2 面片的分层包。

四个 `.output` 键都填不带扩展名的独立前缀。默认格式自动添加 `.h5` 和 `.xdmf`。请在案例包外已有目录选用新名称，同名 `.xdmf.tmp` 也须空出。写完后通过同目录硬链接发布 `.xdmf`，遇到同名文件会停止。若写入中断，单独留下的 `.h5` 或 `.xdmf.tmp` 都不能视为完整结果。请先确认写入作业已经结束，重新运行时另选文件名。已发布的 `.h5` 与 `.xdmf` 可成对移动。用 ParaView 打开 `.xdmf` 并选择 XDMF 3 读取器。截面密度与速度选 Cell Data，表面密度也选 Cell Data，每个面元的 rho 为质心处直接重构值。科学输出与下节的续算配置相互独立。

查看体场时直接打开 `volume.xdmf`。选择 XDMF 3 读取器并 Apply，在 Threshold 中选择单元字段 `fluid_valid`，上下限都填 1，Apply 后再按 `rho` 或 `velocity` 着色。原始块包含被更细层覆盖的格子和全固体格，其密度及速度为 NaN。截面已经剔除这些格子。切格保留整格形状，真实壁面由 `surface.xdmf` 提供。积分权重使用 `fluid_fraction` 乘格体积。

### 可选体场格式

已有配置无需修改。只有体场可改用其他格式。下例保存 AMReX Plotfile，父目录 `out` 须已存在，`out/flow.plt` 必须留给程序创建。

```ini
volume.output = out/flow
volume.format = plotfile
volume.max_staging_mib = 2048
```

| `volume.format` | 结果 | 如何查看 |
| --- | --- | --- |
| `xdmf`（默认） | `out/flow.xdmf` 与 `out/flow.h5` | 按上节查看，不填写 `volume.max_staging_mib` |
| `plotfile` | `out/flow.plt/Step_N` | AMReX 读取目录。ParaView 使用 AMReX BoxLib Grid 读取器，启用所有层级和所需单元数组 |
| `cgns` | `out/flow.cgns/Step_N/rank_R.cgns` | 需启用 CGNS 的程序。每帧按空间分片加载所有文件，关闭自动文件序列分组。不要把各进程文件当作不同时刻 |

两种新格式只认根目录中已发布的 `Complete`。首行标记格式，随后每行给出绝对粗步 N、物理时间、层数、写入进程数。空进程没有 CGNS 分片。未完成目录请保留诊断，续算段改用新前缀。使用各层单元数据时先按 `fluid_valid = 1` 筛选，避免把覆盖粗格计入积分。

`volume.max_staging_mib` 限制每进程的临时字段展开，填写正整数。Plotfile 按本地各层总格数乘 72 字节，CGNS 按本地最大块格数乘 72 字节。两者均包括覆盖格和固体格，不计 ghost。采样缓冲、文件库和网格元数据另计。请先用相同进程数执行 `--check-config`。超预算或未编译所选格式时程序拒绝运行。

### 科学场时间序列　追加到 run.inputs

在上述配置中选取至少一项截面、体场或表面输出，再加入以下可选设置。省略时仍使用终态格式。

```ini
series.interval_steps = 100
```

- 间隔为正整数，以完整 L0 粗步计。所有选中的科学场共用同一时刻。先写本次初态或恢复态，然后在绝对步号为间隔整数倍时写帧，最后补上实际终态。同一步只写一次，包括零步运行。
- 例如，从第 150 步恢复，间隔 100，终步 320，得到 150、200、300、320 步。续算须用新的输出名称。ParaView 时间轴显示求解器的无量纲物理时间，等于粗步号乘粗层时间步长。
- 每个 XDMF 输出项仅有一个 `.h5` 和一个 `.xdmf`。作业正常结束后打开 `.xdmf`，选 XDMF 3 读取器并 Apply，用时间控件切换或播放。运行期间 `.xdmf.tmp` 还未发布。中断后保留原文件，使用独立的有效断点续算。
- 该选项不改变探针、载荷或断点频率。体场较大，可仅选择截面和表面。

### 断点与分区

以下参数写入 `run.inputs`。

| 参数 | 用法 |
| --- | --- |
| `checkpoint.prefix` | 输出目录前缀，例如 `state`。启用后在终态写 `state_步号`，父目录须已存在并位于案例包外，同名目录受保护。 |
| `checkpoint.interval` | 可选正整数，额外按基础网格步数间隔保存。 |
| `checkpoint.hdf5_driver` | 指定 `checkpoint.prefix` 后可选。省略时继承 `io.hdf5_driver`，仅接受 `auto` 和 `mpio`，均使用同步 MPIO。仅控制新断点。 |
| `restart.path` | 已完成的断点目录。保留原案例包与黏度，可更改进程数。停止步和时间均为绝对值，不能早于恢复步和恢复时间。等于恢复时刻时允许零步结束。 |
| `run.mapping` | 默认 `weighted_sfc`，单层和多层均使用 AMReX 加权空间填充曲线分区。多层保留各层的分段顺序。可选 `automatic`（沿用原默认分区）、`weighted_knapsack`（按负载分配）或 `locality_sfc`（另估算跨 rank 通信）。 |
| `run.mapping_weights` | 依次为界面格、缓冲格、反射源和到达路线的额外成本，四个非负有限数，默认均为 1。省略 `run.mapping` 时权重用于 `weighted_sfc`。显式选择 `automatic` 时不得设置权重。 |
| `run.population_budget_mib` | 可选正整数，每个 rank 的 AA 分布函数存储上限，单位 MiB。按分区结果累计所有层和每块的 ghost。超限时预检和求解均拒绝运行。省略时不检查。需另留 Halo、几何、诊断和运行库空间。 |

**断点和诊断输出必须使用不同路径。** 例如 `checkpoint.prefix = state` 且终步为 100 时，探针文件不能也叫 `state_100`。可改用 `centerline.csv`。程序会解析相对路径和目录别名，检查已计划的诊断文件与所有可达周期断点、终态断点及可能的壁钟停止步是否同名。续算时按恢复步号计算。

**以 `Complete` 标记判断断点可用性。** 单层普通求解在保存间隔大于 1 且未启用探针和断点扩展（如 FW-H）时，可在文件同步期间继续计算。每个进程最多保留一个待发布断点。有待发布断点时，程序在每个基础网格步完成后检查进度，所有进程确认同步成功后即可发布标记。下次写断点前或正常结束时，程序会等待尚未完成的发布。若进程突然退出，最近一次保存可能仍未发布，须从更早的完整断点恢复。请保留上一个已完成的断点，勿按目录出现时间清理。

若日志提示正式文件已发布、临时链接清理失败，仍按 `Complete` 判断断点是否已发布。请勿改写遗留的临时文件，它与正式文件可能指向同一份数据。

保存间隔需配合前缀使用。例如从 [UniformFlow](UniformFlow/) 的 `run.inputs` 开始，增加以下两行，保持最大步为 100。

```text
checkpoint.prefix = state
checkpoint.interval = 50
```

首段完成后使用 [restart.inputs](UniformFlow/restart.inputs)，从第 100 步续算至第 150 步。该文件已更换探针输出名和断点前缀。先用 `exaflow --check-config` 加文件名核对元数据，再用 `exaflow --config` 加文件名运行。预检逐层检查 `AA_<层号>/State.h5` 是否存在且非空，按 MPIO 打开档案，核对 AA 类型、长度下限和内置索引长度。遇到缺层请恢复完整目录再预检，不要新建空文件。各块内容及校验和在实际续算读入时检查。需要继续保存时可指定新前缀。请保留完整的断点目录。

#### 并行 HDF5

`io.hdf5_driver` 在前处理和求解配置中分别设置，控制本次写出的案例包、科学场、FW-H 和未单独指定驱动的断点。在标准构建中，省略该参数或设为 `auto`、`mpio` 均使用同步 MPIO，每个逻辑归档生成一个 HDF5 文件。已完成的科学场及 FW-H 归档可直接从同目录 `.xdmf` 打开。其他驱动值会在启动时被拒绝。

当前程序不读取历史分片归档。若需继续使用分片断点，请保留原程序、原案例包和配套归档。切换到当前版本时，请重新生成案例包并从初态运行。

标准构建为每层生成一个 `State.h5`，索引保存在文件内。续算使用 `restart.path = state_100`。只接受与当前案例和模型匹配、头中带 `mpio storage=2` 的 HDF5 V3 断点。旧数据须按[算例升级步骤](README.md#升级旧算例包)重新生成。

**开放面和缓冲的续算。** 按实际使用的边界写入 `inlet=local_regularized_velocity` 和 `outlet=moment_corrected_pressure`。本支线更名前的同算法断点可以直接续算，下一次保存自动使用正式名称。其他出口算法的断点不能混用。正系数 Smagorinsky 与 Type II 缓冲组合还要求 `type_ii_tau=positive_molecular_v1`。缺少适用标识或模型不一致时，预检和启动均会拒绝恢复。可以保留原程序续算，或用兼容的 V25 包从初态重算，另选输出目录。无需为纯周期或仅远场的无缓冲算例补写进出口标识。

**历史分层断点。** 分层精确续算要求断点头包含 `coarse_fine=chen2006_v1`，且模型、精度和案例包等与原计算一致。旧断点缺少该标识时，即使原程序使用了 Chen 2006，也无法只凭文件证明这一点。请保留原程序继续计算，或删除配置中的 `restart.path` 并使用新的输出名从重新生成的算例包开始。不要手工修改断点头。转换 HDF5 容器不会补充算法来源。单层断点不要求该标识。

预检与正式启动按每层格宽检查松弛时间，并检查显式指定的最大粗步数按 2∶1 逐层换算后是否会使最细层的步号溢出。两种入口都检查断点前缀的父目录。检查首个计划周期断点和可确定的终步断点是否重名。续算从恢复步之后的下一个间隔整数倍开始检查。最大步数和模拟时间并用时取最早达到的限制，启用壁钟限制时终步可能提前。若只剩一步，首次壁钟检查前必然完成该步，预检仍核对这个终态断点目录。对于磁盘上已经存在的目录，预检不会逐个探测后续中间步。每次实际保存时仍会独占创建目录，防止并发写入或覆盖已有断点。

**续算时保留探针数据**。启用了固定探针的完整断点内有一份 `ProbeSegments`，每行依次记录组名、粗步采样间隔、本段最后采样步、截至断点的有效字节数和带引号的 CSV 绝对路径。最后采样步为 0 表示本段还没有样本。只有带 `Complete` 的断点可用于恢复。

1. 保留各组原有的 CSV 文件。中断时若未发布，使用同名的 `.partial` 文件。
2. 对每组只保留清单指定的前缀字节，包含表头。旧进程可能已写入更多记录。文件短于该长度时不能确认该段完整。
3. 使用新的输出文件名从该断点续算。保持点表、插值模式、字段顺序和间隔不变。拼接时只保留第一份表头，按绝对粗步号核对时间轴。CSV 文件不嵌入断点，拷贝算例时应一起保留。

下例每 100 个粗步保存一次断点。两个驱动键都可省略，省略后写出格式相同。

```ini
io.hdf5_driver = auto
checkpoint.prefix = state
checkpoint.interval = 100
checkpoint.hdf5_driver = mpio
```

### 资源统计　前处理和求解均可选

普通求解预检和正式运行的 `# storage` 行给出分区后最大的单进程 AA 存储字节数、对应进程，以及初始化时单层四分量宏观场的最大主机暂存量。续算跳过初始宏观场，故该项为 0。两项可能对应不同进程。即使没有设置 `run.population_budget_mib`，也会显示估算。该上限仍只约束 AA 及 ghost。

使用 `--config` 求解时，GPU 默认内存池按需增长，通常无需设置初始预留量。运行记录中的 `# gpu_arena initial_bytes=0` 表示负责写日志的进程未请求初始预留，程序仍会使用显存。各进程实际保留量可查看 `LBM_RESOURCE` 中的 `arena_reserved_bytes`。若部署环境已通过 AMReX 设置了预留量，正常求解会沿用该设置。管理员可通过 `AMREX_THE_ARENA_INIT_SIZE` 指定字节数，AMReX 参数表中的 `amrex.the_arena_init_size` 优先。预检和 T16 统一请求 0。预留量与 AA 字节上限是两项独立设置，均不限制整卡用量。

需要排查内存或慢阶段时，在对应的输入文件添加一行。求解日志可用[离线报告页](RunReport.html)按阶段比较所有进程，详见[操作说明](README.md#离线查看求解日志)。

```ini
log.resource_usage = 1
```

默认关闭。可用 0 显式关闭。T16 纯计时配置请省略此键。

- `LBM_LAYOUT` 按层和实际进程显示有效区格数、子步数、累计 AA 字节数和每粗步累计格点更新量。后者按各层实际格数乘 1、2、4、8 等子步数累加，包括会被细层覆盖的父格。
- `LBM_LOAD` 汇总无格点任务的进程数、更新量最多的进程，以及更新量和 AA 存储的最大值与均值之比。比值 1 表示该项均衡。诊断时还要考虑跨层通信和边界工作的分布。
- `FWH_BATCH` 按进程和积分面批次列出层号、面数、去重后的本地读格数、每次向其他进程发送的 FP64 字节数及主要常驻主机和设备数组容量。逐面 `FWH_PLAN` 用于定位支撑点，不能相加估算合批后通信量。
- `FWH_IO` 在资源诊断开启时也报告固定面积分的累计数据刷新、提交标记刷新及关闭耗时（秒）。各项分别取进程最大值，不能相加估算总耗时。
- `FWH_BUFFER` 在历史恢复或写出时列出本进程单面字段工作区和独立分量区的容量，单位为字节。`row_bytes` 包含本地行数最多的积分面对应的五个 FP64 分量，无需独立分量工作区，保留 `component_bytes=0` 便于对照。上述容量不含完整进程、分配器或 HDF5 内部开销。
- `LBM_STORAGE rank=…` 仅在正式求解初始化后列出各进程、各层的实际 AA、海绵、Halo 缓冲、层间暂存场、层间通信缓冲及奇数步边界链接数和字节。接口记在父层，设备缓冲与主机页锁定缓冲分列。所列为有效存储量，不含全部索引、几何和分配器开销，不能再与内存池数值相加。
- 启用资源日志后，`LBM_OUTPUT_STORAGE` 在探针组绑定后或首帧写完时按进程报告一次。按 `probes`、`grid`、`surface` 区分探针组、截面与体场、曲面。普通主机、锁页和设备数组容量分别用 `host_bytes`、`pinned_bytes`、`device_bytes` 表示。共用读回区及探针汇集缓冲只计一次。统计范围为采样、读回、编码及主要计划数组，不含文件库、短时暂存及分配器余量。FW-H 保留独立的 `FWH_BATCH` 和 `FWH_BUFFER`，其批次的锁页容量已包括在主机合计中。各阶段容量不能与内存池观测值相加。
- `LBM_PAYLOAD` 在初始化或恢复完成后和推进结束时各报告一次。每个 rank 的 `device_bytes` 汇总上述分层数据、AA 和 Halo 计划、边界工作区与 IBM 反射输运设备数组，`pinned_bytes` 汇总 Halo、层间和 IBM 锁页缓冲。按需建立的奇偶步计划在建立后才计入。`ibm_host_bytes` 单列 IBM 反射输运普通主机数组。各分项已纳入对应合计。这里统计有效载荷，未计入分配余量、临时对象、全部诊断及 I/O 缓冲。`run.population_budget_mib` 仍只约束含 ghost 的 AA 分布函数。
- 固定 STL 求解可比较 `surface_read`、`before_ibm`、`ibm_plan` 三个时点的内存池变化。断点日志 `LBM_HDF5` 的 `max_batch_bytes` 是单批传输上限内的实测值，`max_block_bytes` 是最大整块载荷。一个大块可以跨多批，规划主机和设备空间时要另计整块打包。
- `LBM_RESOURCE` 按进程记录阶段耗时及累计主机峰值 `peak_rss_kib`。CPU 前处理记录几何准备、按需粗化和重建、输运审计及写包等阶段。求解按需记录初始化或恢复、运行、断点、科学场帧及末态输出。
- `device_used_bytes` 是当前设备在采样时刻的使用量，可能包含其他进程。`peak_fab_bytes` 是 AMReX 场分配累计高水位。支持查询时还会显示默认内存池和页锁定内存池的在用量与保留量。这些字段不能相加推算整卡峰值。
- `window=init/run` 分开记录准备和运行阶段。`sampled_peak_*` 是该阶段截至当前日志的采样最大值，可能漏掉采样间峰值。RSS 与 FAB 高水位继续按进程生命周期统计。用 `python3 Tests/Core/resource_summary.py solve.log --ranks 2` 查找各项最大值所在的 rank 和 GPU。带 `gpu_uuid` 的整卡用量按设备归组，共享同一 GPU 的进程只取该设备观测最大值。
- `run` 包含步内输出，`package_build_write` 包含几何处理和写入。嵌套阶段不要重复相加。记录使用已有阶段边界，不额外同步 GPU。正式性能比较请关闭该选项。

### 日志与探针　追加到 run.inputs

```ini
log.progress_interval_steps = 20
log.metrics_interval_steps = 10
log.field_summary = 0
log.open_mass_balance = 0

probe.groups = centerline
probe.centerline.points_file = points.csv
probe.centerline.output_file = centerline.csv
probe.centerline.fields = density velocity_x velocity_y velocity_z
probe.centerline.interval_steps = 10
```

固定曲壁 `eb_wmles` 使用 `log.wall_interval_steps` 指定粗步间隔，0 关闭。可配不带扩展名的 `wall.output` 前缀生成 EB2 面元 HDF5 和 XDMF。最后细步的壁面响应与粗步平均载荷分开报告。

单层 `wall.model = spalding` 可设置 `log.wall_interval_steps = 200`，默认 0 关闭。正整数表示每隔多少个基础步输出一次 `PLANAR_WALL_TARGET`，独立于常规指标间隔，纯推进计时须关闭。每步使用推进前的采样值，`[begin,end)` 内的 `low_x low_z high_x high_z` 是流体作用于低、高 y 壁面的目标切向应力，按壁面面积和步数平均。各分量乘以 `duration` 得到单位面积目标冲量，再乘单侧面积得到该侧总目标冲量。同窗的 `PLANAR_WALL_ACTUAL` 用相同符号与单位报告编码后读回的实际应力。其 `max_abs_error` 是窗内所有壁面格、步与切向的最大绝对目标偏差，`max_abs_mass` 是单格五条出入链接的净质量差绝对最大值。两项极值均不做面积或时间平均。

在 `shifted_centered` 下，目标值采用接收格插值后的剪切，周期积分保持原请求。实际冲量以接收格收到的入射分布与反射后读回值之差计算，排除沿壁输运。`max_abs_mass` 同样按接收格比较，避免把跨格输运计成质量泄漏。

断点与终态提前结束当前窗口，空窗不输出。续算从恢复步开始，下个常规输出仍在间隔的整数倍步。合并相邻窗口须按 `duration` 加权，回滚后应舍弃旧日志中断点之后的区间。此日志不写入断点。

同一个窗口的 `PLANAR_WALL_UNITS` 给出低、高两侧的摩擦速度 `low_u_tau high_u_tau`、第一格中心 `low_first_y_plus high_first_y_plus` 和采样格中心 `low_sample_y_plus high_sample_y_plus`。采用实际壁面切向应力的面积、时间平均向量，uτ = √(‖⟨τ⃗⟩‖/ρ_ref)，参考密度固定为 1。第一格距壁 h/2，采样格距壁 (layer−0.5)h，分别乘 uτ/ν 得 y⁺。窗口内或壁面上方向相反的应力会抵消。此值不能用于判断局部峰值或回流区的网格分辨率。跨窗口合并时先按 duration 加权合并实际应力分量，再计算摩擦速度与 y⁺。

单层 `wall.model = spalding` 可另设 `log.planar_profile_interval_steps = 200`。默认 0 关闭，纯推进计时须关闭。启用后在初态或恢复态、间隔整数倍、保存断点及终态输出 `PLANAR_PROFILE`，同一进程运行内同一步只输出一次。每行是完成步 `step` 时第 `j` 层的 x、z 平面平均值，j 从低 y 壁的 0 开始。各层量均取全局方向。

- `rho rho_u rho_w` 为密度和两切向动量密度，速度含半步力修正。`u v w` 为 x、y、z 速度，`uu vv ww uv uw vw` 为未扣均值的二阶矩。
- `tau_effective` 为该时刻逐格有效松弛时间的平面算术平均，包含亚格子贡献。与预检中的 `tau_molecular` 相减，再乘 h/3，可得该平面的平均无量纲涡黏度。剖面不提供逐格极值。
- `mol_xy sgs_xy mol_zy sgs_zy` 是两个切向的分子剪切和亚格子剪切。已解析雷诺剪切需由时间窗内的原始矩计算。剖面是瞬时采样，间隔独立于壁面逐步积分。比较两个时间窗时，分别用各窗的一阶和二阶原始矩计算协方差，避免把两窗均速的差异计入湍流脉动。

单层计算可设置 `log.field_summary = 1` 输出末态紧凑统计量和位置哈希，用于跨分区对照。默认关闭，不写整场数据。分层计算和纯推进计时不接受该诊断。

进度间隔为正整数，默认 100 步。本次运行推进的第一步和最后一步也会报告进度。统计间隔为非负整数，默认 0，关闭周期统计。启用后，在绝对粗步号 1、间隔的正整数倍及终态输出指标，同一步只输出一次。续算沿用原步号。

单层 `LBM_METRICS` 和分层 `LBM_COMPOSITE_EXTREMA` 都输出最小密度 `min_rho`、最小物理分布 `min_f` 和最大马赫数 `max_ma`。分布取解码后的 f，速度包含适用的半步力修正。Ma ≥ 0.3 超出当前低马赫目标，日志不会自动修改速度或触发 Ma 停机。非正或非有限分布仍会使检查失败。

分层统计在各层时间同步后进行。设置 `log.metrics_interval_steps = 1` 可覆盖每个完成的粗步，中间细子步的峰值可能更高。设为 0 时分层仍输出末态。统计排除被细层覆盖的粗格，保留有效区内的固体和切格，与 `LBM_COMPOSITE_METRICS` 的格子积分范围相同，极值不乘体积。

当一次有效采样的 `max_ma ≥ 0.3`，附加一行 `LBM_MACH_PEAK`。单层要启用 `log.metrics_interval_steps` 才会输出 Ma。分层沿用复合极值的采样时刻，含末态。该行提供本次采样的一个最大值位置。

- `step` 是基础层步号，`level` 从 0 开始，`level_step` 是该层完成步号，`rank` 是本次分区中的所属进程。
- `cell` 是该层全局格点索引 i,j,k，`position` 是无量纲格心 x,y,z。即使是切格，位置也取格心。峰值并列时先取最细层，再取最小全局块号，最后按块内 x 最快、z 最慢的顺序取第一个格点。改变分块可能改变并列时的选择。
- 查看[离线报告](RunReport.html)可获得首次及最高超限采样的格心点表。对固定 STL 须先确认流体归属，全固体格不能用作探针。可从更早的断点或初态复跑，设置探针间隔使其覆盖目标步号。第 0 步不输出探针。

没有触发时不增加定位扫描或 MPI 归约。频繁超限会增加采样成本。报告没有捕获两次采样之间的峰值，不会修改推进、限幅或停止条件。

固定 STL 的质量检查应使用 `LBM_IBM_FLUID_MASS` 和末态 `LBM_IBM_MASS` 中扣除固体占据体积后的 `fluid_mass`。均匀密度封闭域的初始质量是初始密度乘 `fluid_volume`。开放域可设置 `log.open_mass_balance = 1`。默认关闭，仅适用于含开放面的普通求解，纯推进计时不可用。

每条 `LBM_OPEN_MASS` 覆盖基础步 `(begin,end]`。从初态或恢复步起，按物理统计时刻、断点和终态分窗，同一步只结算一次。关闭周期统计后仍在写断点和结束时结算。没有推进时没有收支行。每次续算从断点质量重新起算。

- `initial` 和 `final` 是窗口两端的流体质量，分层去除粗细重复覆盖，固定 STL 扣除固体占据部分。各量采用案例的无量纲单位。
- `incoming`、`outgoing` 累计所有开放面跨界分布携带的质量，共用斜链计一次，无滑移回弹不计。净流入率 `net_rate = (incoming - outgoing) / duration`。
- `replacement` 是外推对已经到达格点的分布所作的质量改写，`sponge` 是 Type II 缓冲层的质量源项，两者按增质量为正。
- `residual = final - initial - (incoming - outgoing) - replacement - sponge`，`relative_residual = residual / initial`。编码舍入和未计入的内部质量变化会进入残差。小残差仅说明收支相符，仍须单独评估外推改写和缓冲对物理结果的影响。

开启后逐步在 GPU 统计边界与有效缓冲格，按窗口归约。缓冲区采样有额外同步，窗口端点按需计算流体质量。用 [RunReport.html](RunReport.html) 查看累计收支和相对残差绝对值最大的窗口。

#### 分组探针插值

**探针只在采样间隔的正整数倍步采样。** 不采第 0 步，终步不额外补采。例如运行 105 步、间隔 10 步时，最后一次采样在第 100 步。若运行不足 10 步，结果文件只有表头。

省略探针段即可关闭采样。启用后，每组指定点表、输出文件、字段和正整数采样间隔。组名唯一，只用字母、数字和下划线，多组用空格分隔。字段可从示例四项中任选，不能重复。

[点表](UniformFlow/points.csv)首行固定为 `x,y,z`，每组 1 至 65,536 个点，每行一个物理坐标。各轴须满足下界 ≤ 坐标 < 上界，本例 x = 128 越界。结果列名保留 `rho ux uy uz`。同一点表可供多组使用，各组独立选择插值方式。

- 显式指定 `probe.centerline.interpolation = cell` 时， 返回该点所在的最细有效格的宏观量。预检和启动均拒绝落在全固体格的点。切格返回该格流体的宏观量。
- 默认采用 `probe.centerline.interpolation = linear`，在请求坐标处对密度和各速度分量分别做格心三线性插值。所有非零权重的支撑格必须为同层完整流体格。周期方向跨边界取对应格，非周期越界、跨层支撑或碰到切格与固体时拒绝采样。探针允许布在吸收区，那里读到的量受吸收处理影响。

重新生成案例包后从第 0 步开始。若需要所在格读数，请为该组显式配置 `interpolation = cell`。

CSV 中的层号和格索引均标识请求坐标所在的单元。用同一模式拼接续算前后的时间序列，插值模式随运行配置保存，CSV 表头和断点分段清单不区分模式。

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


## 三维扰动通道

`ChannelWMLES/perturbed.inputs` 随启用基准案例的 CPU 安装包提供。用它代替均匀启动的 preprocess.inputs，搭配同目录 [run.inputs](ChannelWMLES/run.inputs)。请在空目录操作。两个前处理文件默认都写入 channel，不能混用已有案例包。

```sh
exaflow_preprocess --check-config perturbed.inputs
exaflow_preprocess --config perturbed.inputs
exaflow --check-config run.inputs
exaflow --config run.inputs
```

`case.type = channel_wmles` 选择初态和边界，求解阶段的湍流模型、壁面律及采样层仍由 run.inputs 指定。只支持单层、初始密度 1、高度 2，流向长度可选 6 或 12，展向宽度可独立选 3 或 6。各轴格数等于对应长度乘同一个整数 H，H≥4。H 是半高的格数。模板 H32 采用第 5 层采样。H48 对照将格数设为 288 96 144，在求解文件设 `wall.sample_layer = 7`。较小网格要相应检查采样层是否越过半高。

下列键均须在前处理文件显式填写有限数值。表中为 H32 研究配置。初态坐标相对于区域下角，速度、长度和力密度都使用案例的无量纲单位。修改后须重新前处理并从新初态运行。

|键|模板值|含义|
|---|---:|---|
|`force.density_x`|0.000016|均匀流向力密度，正数|
|`initial.centerline_velocity`|0.088|初始平均剖面的中心速度，正数|
|`initial.profile_exponent`|0.2|初始剖面 [y(2−y)] 的幂指数，正数|
|`initial.streak_amplitude`|0.009|流向条带扰动的速度幅值|
|`initial.roll_amplitude`|0.009|主涡对的法向速度幅值，展向分量按流函数配对|
|`initial.phase_modulation`|0.45|主涡对的流向相位调制幅度，弧度|
|`initial.asymmetric_amplitude`|0.002|打破双壁对称性的流向扰动系数|
|`initial.box_mode_amplitude`|0.001|跨全域的涡对法向速度幅值，展向分量随域宽配对|

扰动幅值可取零或改变符号。关闭全部扰动后仍为幂律剖面。修改参数时核对低马赫条件，输入检查不保证推进稳定。模板的 100 步只检查启动，无法评定统计稳定性。常规求解日志不含研究程序的逐壁应力积分和脉动统计。
