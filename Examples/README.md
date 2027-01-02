# exaflow 用户使用手册

已安装程序可直接更换模板、网格、参数、STL、分区和卡数。支持范围内的计算只需配置文件和相应的 MPI、OpenMP 及 GPU 运行环境，无需 Python 或重新编译。新增算法或几何能力则需更新程序。

本版要求 **Open MPI 5.0.11**，工作站配置启用 UCX 并使用主机暂存。在干净会话加载配套工具链，核对 `mpirun --version` 和 `ldd bin/exaflow` 中的库路径。旧启动器与新版库不可混用。若报版本不符，检查 PATH、LD_LIBRARY_PATH 及作业脚本，使用同一前缀的启动器和动态库。

本版只提供 `exaflow_preprocess` 与 `exaflow` 两个生产命令。将发布包解压到新目录，更新作业脚本和 PATH，模板改从 `share/exaflow` 复制。不要叠加解压到旧安装目录，旧目录里的命令链接不会由解压程序移除。核对 `command -v exaflow` 指向新安装。

```sh
# 从解压后的 exaflow 目录设置本次作业环境
export EXAFLOW_ROOT="$PWD"
export PATH="$EXAFLOW_ROOT/bin:$PATH"
```

[第一次运行](#第一次运行) · [选择模板](#选择模板) · [模型和载荷](InputNames.md#模型和载荷) · [核对结果](#核对结果) · [升级旧算例包](#升级旧算例包)

## 命令行输入

前处理、求解和计时验证程序只接受 `--check-config 文件名` 或 `--config 文件名`。每次指定一个文件。不能直接传入 AMReX 输入文件、附加 `键=值` 或用命令行覆盖参数。批量计算时为每个任务准备独立配置并先预检。

## 离线查看求解日志

在求解配置中加入 `log.resource_usage = 1`，按需设置 `log.metrics_interval_steps`。运行[平壁通道](ChannelWMLES/README.md)前处理后，分别保留两段标准输出。

```sh
exaflow --config statistics.inputs > first.log
exaflow --config restart.inputs > second.log
```

固定驱动 Reτ=587.19 标准通道可用[平壁通道统计](ChannelWMLES/Statistics.html)合并首段和续算日志，查看流量、实际摩阻、末窗趋势和统计精度。详见[适用条件](ChannelWMLES/README.md#多段统计)。

在现代浏览器打开安装目录中的 [RunReport.html](RunReport.html)，选择一个日志。页面分段读取本地文件，无需网络、Python 或上传。多卡作业需合并所有 rank 的标准输出，保留每条记录的原始行，不要加进程名前缀。一次只选一段，避免拼接不同分区和重启前后的数据。

- 先看最大 Ma 和最小分布的采样步号。若 Ma ≥ 0.3 且有 `LBM_MACH_PEAK` 记录，可复制首次及峰值位置的 CSV 点表复跑探针。
- 开放域可在求解配置加 `log.open_mass_balance = 1`，查看平均净流入率、外推改写量、缓冲源项和残差。[字段和结算时刻](InputNames.md)说明如何核对质量变化。
- 在进程明细中切换 run、checkpoint 或 frame 等阶段，输入 rank 查看它的阶段排名、实际更新量与 AA 存储量。报告按每个 rank 的阶段累计值比较，要求同一阶段各进程步号齐全。重复、截断和缺失会显示提示。耗时最大值与平均值之比受等待和输出影响，正式性能测试仍应关闭资源日志。
- `run` 折合时间等于最长进程的 run 秒数除以本段实际完成的粗步数。恢复作业会扣除恢复步号，零步作业不显示该值。单独的终态断点可能在 run 之后。各字段见[输入说明](InputNames.md)。

## 从工程物性换算求解输入

用浏览器打开安装目录中的 [Units.html](Units.html)。可离线使用，无需安装 Python。输入 SI 参考长度、参考速度、运动黏度和估计峰值速度，再给出相同参考量在算例中的无量纲长度、速度、L0 格距和最细层编号。格距用无量纲域长除以该方向格数，三个方向须一致。选择示例会覆盖换算输入，保留粘贴的日志。

1. 将页面给出的 `fluid.kinematic_viscosity` 写入求解配置。前处理几何和 STL 的 SI 坐标除以页面给出的长度单位，速度除以速度单位，物理秒数除以时间单位。沿用无量纲配置和案例包，页面不会改写文件。
2. 前处理后运行 `exaflow --check-config run.inputs`，把同一次输出的 `# model_identity` 和各行 `# model_level` 粘贴到页面，核对黏度、格距及分子松弛时间。除格距外还要独立确认实际几何和速度与换算尺度一致。日志匹配不会检查实际峰值 Ma。
3. 平壁可给出估计摩擦速度，在包含 `sample_distance` 的日志下查看采样点物理距离与预计 y⁺。参考速度取摩擦速度时，页面中的 Re 为 Reτ，峰值速度须按实际流速估计。
4. 单层平壁通道可把参考长度设为半高 δ，再填目标 y/δ。页面按两壁之间的格数 ny 和格心位置 (2L−1)/ny 给出最近可用的 `wall.sample_layer`，等距时取靠壁层。请先确认 ny 与实际案例包一致。网格加密后重新计算 L，并核对实际高度、偏差和预计 y⁺。如果误差不可接受，请调整网格。页面仅核对给定尺度和日志字段，无法从模型记录确认几何边界。

[高雷诺数通道](ChannelWMLES/README.md#高雷诺数通道流-reτ5200)示例取目标 0.1。半高 35 格对应第 4 格，半高 25 格对应第 3 格。两者预计 y⁺ 均为 518.5897，但后者在成熟窗口的流量和速度剖面超差。采样高度匹配不保证精度。

TGV 示例用 U*=0.04、L*=1、域长 2π、192 格，得到 Re=1600、ν*=0.000025。槽道示例取半高 0.1 m、摩擦速度 0.1 m/s、ν=0.01/587.19 m²/s，半高与摩擦速度的无量纲值为 1 和 0.004，对应 [H32 输入](ChannelWMLES/run.inputs)。改变 U* 需同步换算初始速度、入口速度、驱动力和时间。以密度基准归一后，单位质量体积力对应加速度，SI 加速度乘以长度单位再除以速度单位的平方得到无量纲加速度。

## 选择模板

安装目录为 `share/exaflow/`。基础组件提供下表前四项。启用基准案例的 CPU 安装包另提供六套生产模板和通道扰动初态。最后一项 T16 随独立验证组件安装。

| 目录 | 计算 | 终态检查 |
| --- | --- | --- |
| UniformFlow | 均匀来流，100 步 | `centerline.csv` 的三点时间序列 |
| [WallComparison](WallComparison/) | 静止无滑移壁与完全滑移壁，10 步 | `slip.csv` 的两处近壁速度 |
| [ChannelWMLES](ChannelWMLES/README.md) | 单层平行板通道，Smagorinsky + Spalding，100 步 | 均匀启动只查流程。另有两段各 200 步的壁面统计与续算示例 |
| [Assembly](Assembly/README.md) | 两份独立 STL 的固定双球 | 分体与总载荷 |
| TGV3D | 64³ 全周期 Taylor–Green 涡，11 步 | 第 10、11 步 `LBM_METRICS` |
| SquareDuct | 32×8×32 方管，沿 y 方向施加均匀力，400 步 | `sample_plane.xdmf` 的 1,024 个格心 |
| FixedSTL | 固定 STL，选 `external.inputs` 外流区域加密或全周期显式布局 | 载荷、中心截面和表面密度 |
| NonconvexSTL | L 形非凸体，与 FixedSTL 共用 EB2 | 基础反射输出切面和表面。 |
| RefinedTGV | 全周期两层嵌套 | 中心截面 |
| RefinedSphere3D | 四层球体，x 入口出口，y 自由滑移和对称，z 远场，六面缓冲 | 载荷、中心截面和表面密度 |
| SquareDuctScaling | 验证版 T16，128³ 单卡示例 | 仅日志中的 20 步计时 |

需要三维扰动初态时，按[三维扰动通道](InputNames.md#三维扰动通道)在新目录中搭配 `ChannelWMLES/perturbed.inputs` 和原 `run.inputs` 使用。

每个工况将完整模板复制到独立可写目录，保留点表、STL 和布局文件。按[第一次运行](#第一次运行)依次预检、写包、再次预检并求解。更改几何、网格、边界、初态或体积力时重新写包，重算时更换探针或截面输出名。短程结果用于检查流程，方管 400 步不能证明已达稳态。

### 单卡运行

在已设置 `PATH` 的单卡环境中，进入模板副本后执行以下命令。仅在上一步成功时继续。命令适用于使用默认文件名的生产模板。FixedSTL 外流输入和独立 T16 验证另见下文。

```sh
exaflow_preprocess --check-config preprocess.inputs
exaflow_preprocess --config preprocess.inputs
exaflow --check-config run.inputs
exaflow --config run.inputs
```

RefinedTGV、RefinedSphere3D 和 NonconvexSTL 可用 ParaView 打开 `center.xdmf` 查看终态格心场。后两者另有 `surface.xdmf`，记录表面面元质心密度。物理结论需独立验收。

第一次使用先复制 UniformFlow。普通固定物体外流按 `FixedSTL/README.md` 选用 `external.inputs`，无需指定球心、半径或扰动。预检摘要中核对六面的有效类型，周期面必须成对。见[边界配对表](InputNames.md#六面边界)。

局部加密可从 `RefinedTGV/preprocess.inputs` 的单区域或 `RefinedSphere3D/preprocess.inputs` 的多区域模板开始。在前处理配置中指定物理角点和层号。默认保留固体内部原分块。固定 STL 区域模式可显式开启整块粗化，精确布局模式保留指定的块。详见[区域输入、粗化开关和布局复用](InputNames.md#用物理坐标指定加密区域)。

## 选择壁面模型与分区

普通固定 STL 使用默认的 `wall.model = resolved`。单层平行板通道使用 [ChannelWMLES](ChannelWMLES/README.md) 模板。若要在固定加密 EB2 单体上启用壁面函数，请检查零体力、缓冲限于 L0 和最细层面元条件，再按[固定曲壁配置](InputNames.md#固定曲壁-wmles)修改求解文件。多体 Assembly 仍不支持该壁面律。[RefinedSphere3D](RefinedSphere3D/README.md) 可复用已含六面缓冲的 V25 包。

前处理写出的网格块可供不同卡数复用。求解默认按 AMReX 加权空间填充曲线（`weighted_sfc`）分配网格块。若旧作业依赖原默认分区，显式设置 `run.mapping = automatic` 并去掉 `run.mapping_weights`。比较性能时保留原始配置、实际进程数和 GPU 分配记录。

## 第一次运行

将 [UniformFlow](UniformFlow/) 整个目录复制到可写的共享工作区，从副本中启动两个程序。以下命令假定已按本页开头设置 `EXAFLOW_ROOT` 和 `PATH`。使用作业系统时按站点要求申请资源并替换启动命令。

```sh
cp -R "$EXAFLOW_ROOT/share/exaflow/UniformFlow" my-flow
cd my-flow

# CPU 作业，先预检，再写入案例包
mpiexec -n 2 exaflow_preprocess --check-config preprocess.inputs
mpiexec -n 2 exaflow_preprocess --config preprocess.inputs

# GPU 作业，前处理成功后执行
mpiexec -n 1 exaflow --check-config run.inputs
mpiexec -n 1 exaflow --config run.inputs
```

两次检查都应看到 `CONFIG_OK` 和零退出码。前处理检查会构造网格，不写案例包。求解检查需要可用的 GPU 和已完成的案例包，会读取包头、检查探针点表和输出路径，续算时还会逐层打开断点检查元数据。预检不加载整场初态、不推进、不写探针。预检不能保证显存足够或数值稳定。

| 文件 | 何时编辑 | 修改后执行 |
| --- | --- | --- |
| [preprocess.inputs](UniformFlow/preprocess.inputs) | 改域尺寸、格数、分块、初态或边界 | 换新包目录，重新前处理和求解 |
| [run.inputs](UniformFlow/run.inputs) | 改黏度、停止条件、日志或采样频率 | 复用案例包，重新求解 |
| [points.csv](UniformFlow/points.csv) | 移动、增加或删除探针 | 复用案例包，重新求解 |

## 核对结果

1. 前处理成功后，`package/` 中应有 `Header`、`Manifest` 和 `Complete`。包头标识为 `LBM3D_CASE_V25`。两阶段的 `package.directory` 必须指向同一目录。
2. 求解启动时核对网格 `128 × 64 × 64`、格宽 1、x 方向入口和出口、y/z 周期边界以及运动黏度 0.06。
3. 完成 100 步后，`centerline.csv` 包含 1 行表头和 30 行数据。3 个探针在第 10、20、…、100 步各采样一次。均匀流的密度应接近 1，x 速度接近 0.02，y、z 速度接近 0。
4. 每次生产运行在启动目录生成 `exaflow-preprocess-*.inputs` 或 `exaflow-solve-*.inputs`。首行以 `# exaflow` 开头，`# numerical_core=LBM3D` 标明数值核心。文件记录程序版本、MPI 进程数、工作目录和生效参数。成功时末尾有 `# completed`，求解记录还包含完成步数、模拟时间和停止原因。保留这些文件、点表、案例包和作业日志以便复现。

## 再算一组黏度

把 `run.inputs` 另存为 `run-nu003.inputs`，只改下列两行。其余设置不变。

```ini
fluid.kinematic_viscosity = 0.03
probe.centerline.output_file = centerline-nu003.csv
```

在原工作目录运行 `mpiexec -n 1 exaflow --config run-nu003.inputs`。省略 `restart.path` 时从案例包的第 0 步开始。若改入口速度，请同时更换两份配置中的包目录，重新前处理。

配置预检会显示每个进程所需 AA 存储量中的最大值。如需逐层查看分区与内存，可在前处理或求解输入中设置 `log.resource_usage = 1`，见[资源统计](InputNames.md#资源统计前处理和求解均可选)。普通运行的生效配置记录会列出程序路径。通过 Linux 安装包启动时，若能找到对应的 `SHA256SUMS` 条目，`manifest_sha256` 记录清单声明的程序摘要。解包后仍须在安装包根目录执行 `sha256sum -c SHA256SUMS`。

## 从第 100 步续算

使用新的 UniformFlow 副本。首次运行前在 `run.inputs` 中增加 `checkpoint.prefix = state`，按上面的首次运行步骤完成 100 步。保留案例包和整个 `state_100` 目录，在同一工作目录执行以下命令。

```sh
mpiexec -n 1 exaflow --check-config restart.inputs
mpiexec -n 1 exaflow --config restart.inputs
```

[续算配置](UniformFlow/restart.inputs)的目标步号是 150，本段再算 50 步。`centerline-resumed.csv` 应有 15 行采样数据，终态断点为 `continuation_150`。周期保存、归档保留和中断后的探针拼接见[断点与分区](InputNames.md#断点与分区)。

## 常见问题

| 现象 | 处理方法 |
| --- | --- |
| 提示缺少键、未知键或重复键 | 按报错文件和行号检查拼写。每个键仅写一次，前处理和求解文件分开使用 |
| 提示案例包目录已存在 | 已有包可直接用于求解。新工况使用新目录，不要提前创建包目录 |
| GPU 报显存不足 | 查看 `# gpu_arena` 和 `# storage`，检查同卡的其他进程。普通求解默认按需分配，若预留过大请核对运行环境。用 `log.resource_usage = 1` 记录分阶段用量 |
| 提示输出路径冲突 | 换新文件名或新工作目录。确认目录支持硬链接。检查同名的 `.partial` 或 `.xdmf.tmp` 是否由未结束的作业占用，或由中断、发布失败的作业留下 |
| 探针写入、断点登记或发布失败 | 确认剩余空间和写权限，检查日志指出的临时文件是否被移动、截断或另建硬链接。运行期间请保留临时文件原样。续算只采用带 `Complete` 的有效断点，并按 `ProbeSegments` 记载的字节数截取原探针段 |
| 结果只有表头 | 确认推进步数至少达到一次采样间隔 |
| 多卡启动失败 | 每个求解进程绑定一块 GPU，所有进程须访问同一案例包。前处理与求解可使用不同进程数 |

## 查看科学场

在 `run.inputs` 中用 `plane.output`、`plane2.output`、`surface.output` 和 `volume.output` 分别指定不带扩展名的输出前缀。升级配置时请按[参数说明](InputNames.md)改写这些键并去掉文件后缀。探针保留 CSV 文件名。同步 MPIO 为每项科学场生成一对文件，例如 `volume.output = flow` 对应 `flow.h5` 和 `flow.xdmf`。在 ParaView 中打开后者，选择 XDMF 3 读取器。表面 `rho` 为面元质心处的 Cell Data。

分层截面填写物理位置，表面密度只用于分层 EB2 包。可直接在 ParaView 打开 `center.xdmf` 或 `surface.xdmf`，保持配套 HDF5 文件与之同目录。[并行 HDF5 配置](InputNames.md#并行-hdf5)仅接受 `auto` 和 `mpio`。

## 升级旧算例包

**所有旧案例包和断点均需重新生成。** 标准构建写入 `LBM3D_CASE_V25`，主清单首行末尾须有 `storage=mpio`。即使原 V24 也是同步 MPIO，仍须重新前处理。

仅当试用构建启用 `LBM_NATIVE_CASE_FIELDS` 且前处理配置省略 `io.hdf5_driver` 时，才写出 VisMF 算例包。包标识为 `LBM3D_CASE_VISMF_2`，规则场标识为 `LBM3D_VISMF_2`，其余记录仍使用 MPIO。

1. 保留原程序、包、断点和历史输出。将原始配置、几何、加密布局和测点输入复制到新目录。删除 `surface.eb_wall_guard`、`surface.eb_wall_sampling`，包括取值为零的设置。
2. 将两份配置的 `package.directory` 指向同一新目录。删除旧的 `restart.path`，更换断点前缀、探针、科学场和 FW-H 输出路径。
3. 按[第一次运行](#第一次运行)重新预检、写包，从第 0 步求解并生成新断点。续算只使用本代程序及其配套案例包。禁止修改旧文件的标识或拼接不同代的历史。

V25 将已生成的曲面支撑表和分区提示纳入主清单。请将整个包保存在同一目录结构中。请求曲面密度时必须有 `SurfaceSupportV2`，支撑不足时应检查几何与网格后重新前处理。

**EB2 包**指含固定实体几何的 V25 算例包。以 `RefinedSphere3D/preprocess.inputs` 为例，填写 `surface.stl_file` 后，前处理程序调用 AMReX 的嵌入边界模块 EB2，计算球面切过的格子、流体体积、壁面位置和法向。LBM3D 根据这些信息生成反射输运数据，一并写入算例包。用户无需另备 EB2 文件。没有实体的均匀流和 TGV 也使用 V25，包内没有这些几何记录。

## 六面边界和分组探针

每个面独立填写类型和参数，周期面必须成对。速度入口填写速度，密度出口填写密度，远场填写两者。可以将 `x_min` 设为远场并保留 `x_max` 密度出口。参见 [UniformFlow](UniformFlow/preprocess.inputs) 和[六面边界](InputNames.md#六面边界)。

采样时按 [run.inputs](UniformFlow/run.inputs) 填入 `probe.groups` 和各组的点表、输出路径、字段与采样间隔。只有一组时也要写明组名。探针默认在请求坐标做三线性插值。若要复现旧的所在格读数，显式设置该组的 `interpolation = cell`。详见[分组探针](InputNames.md#分组探针插值)。

## 安装后验证

普通计算只需两套程序和配置。验证组件另需 Python 3.10 或更新版本。标准验证中的方管检查用 NumPy 和 h5py 读取 HDF5 截面。请在执行验证的虚拟环境或系统环境安装这两个包，验证子进程会忽略用户目录和 `PYTHONPATH`。以下命令在单机四卡 Linux、Open MPI 环境中运行。先按安装说明设置 `EXAFLOW_ROOT`，再进入可写的工作目录。直接执行验证脚本，由它启动 MPI。功能检查按 0～3 号设备运行，仅在已分配全部四卡且未设置设备掩码时使用。

```bash
tool="$EXAFLOW_ROOT/verification/bin/exaflow_verify.py"
python3 "$tool" check-01
```

默认依次执行三项。单独复测时可用 `python3 "$tool" check-02 --case sphere`，为每次运行选择尚不存在的结果目录。

| 选项 | 实际检查 |
| --- | --- |
| `tgv` | 64³ TGV 初态、10／11 步质量与 1／2／4 卡摘要。每份摘要须包含四个宏观量和 19 个分布函数分量，每项恰好出现一次 |
| `duct` | 受力方管速度与解析剖面对照、网格收敛与跨卡一致性 |
| `sphere` | 四层小球，1／2／4 卡各运行两个粗步。核对每份断点的 Chen 2006 标识、层级时钟与原包头，由同一生产程序在单卡上逐份预检恢复，再按全局块号逐字节比较各层 AA 数据 |

查看 `summary.json` 的 `status`、程序摘要和分项日志。只有命令正常退出且分项报告全部通过才算成功。失败时先查看相应的 `.log`。小球的 `sphere/result.json` 中，`restart_preflights` 列出六次恢复预检。预检检查断点能否被生产程序接受，不推进时间步。临时包、科学场和断点随临时目录清理。方管与 TGV 复用项目标准测试输入和判据。短程检查不替代工况物理验收。

## 性能验证

T16 为独立的性能验证组件。与生产案例一样，模板必须写齐六面边界。旧计时输入需重新生成，原校验和仅用于原版本复现。复制安装根目录下的 verification/share/exaflow/SquareDuctScaling，前处理仍用 bin/exaflow_preprocess，求解改用 verification/bin/exaflow。生产版拒绝计时请求。

示例使用项目双 NUMA、四卡 V100 工作站的正式启动配置，要求 Open MPI 提供 UCX PML。程序在单卡、双卡和四卡上都显式使用 UCX。启动失败时先检查 MPI 组件和设备分配。其他环境可省略 `--launch-config` 继承调度设置，或传入本站配置。以下单轮命令仅作试跑。

```bash
python3 "$tool" timing-01 --case scaling --grid 128 --repeats 1 \
  --launch-config "$EXAFLOW_ROOT/verification/share/exaflow/benchmarks/SquareDuctScaling/workstation.json"
```

`--grid` 可选 128、256、512。每档覆盖强弱扩展，10 步预热后计时 20 步。默认重复 3 次。用 `summary.json` 中的 `cases.scaling.mpi_options` 核对实际公共启动参数，完整启动命令见 `scaling/strong/commands.jsonl` 和 `scaling/weak/commands.jsonl`。128 档效率仅供参考。单次试跑或独占性未确认时，`performance_eligible` 为假。正式对照必须具有全窗口独占记录，才能指定 `--resource-isolation exclusive --isolation-evidence 记录位置`。
