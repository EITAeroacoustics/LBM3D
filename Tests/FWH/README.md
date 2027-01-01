# P2-A 人工双桨数据和解析对照

从仓库根目录运行，Python 3.10 以上版本，仅用标准库。

```bash
python3 -B Tests/FWH/check_p2a.py
python3 -B Tests/FWH/check_p2a.py --export /tmp/fwh-p2a-example
```

第一条命令核对已保存的输入和预期，打印各指标和各区域的最大误差，失败返回非零。第二条命令生成并回读一份新样例，目标目录必须尚不存在。正式验收用第一条，避免把刚生成的预期作为唯一对照。

## 提供给下一阶段的两份数据

- [人工输入](reference/dual_rotor.json)包含区域运动、零相位网格和四帧场值。面名字典的键为 surface_id，每个区域只定义一次运动。elements 的 vertices 是从 0 开始的外向顶点环。frames 中 fields 按面名、面内稳定编号、分量排列，分量顺序为密度、惯性速度 x/y/z、压力扰动。帧步号 2、4、6、8 对应时间 0.5、1、1.5、2。绝对速度是编码场，不叠加壁速。
- [解析预期](reference/analytic.jsonl)每行一个样本。按 surface、surfel_id、step 关联，包含时刻、实际质心、单位外法向、面积、壁速和五分量场值。预期中的质心会随时间变化。P2-B 写文件时只保存零相位几何一次，不能把这份预期当作写入输入。

这两份文件用于开发和回归，不定义生产存储格式。XDMF 与 HDF5 的路径、时序布局和目标读取器兼容性见[已冻结接口](../../Source/SurfaceSampling.md#4-存储与续算)。P2-A 不运行声学积分，不需要观测点。

## 几何与运动

| 面名 | 几何 | 面元数 | 运动区域 |
|---|---|---:|---|
| envelope | 对角点 (−2,−1,0) 和 (10,7,8) 的闭合盒 | 6 | fixed |
| wall | 对角点 (−1,2,3) 和 (0,4,5) 的静止块 | 6 | fixed |
| front_blades | 原点 (2,3,4)，三条轴向直角边长 (0.5,1,0.75) | 4 | front |
| rear_blades | 原点 (6,3,4) 与 (7,3,4)，边长分别同前桨及其一半 | 8 | rear |
| hub | 附加试验，原点 (1.25,3,4)，边长 (0.25,0.125,0.25) | 4 | front |

盒面依次为 x−、x+、y−、y+、z−、z+。每个四面体按 x、y、z 低坐标面及斜面编号。后桨第二体编号从 4 开始。前后桨按协议 R01、R02 绕 +x 旋转，初相位分别为 0、π/2，角速度分别为 π/2、−π。两者的零相位点 (2,4,4)、(6,4,4) 在第 4 步到达 (2,3,5)、(6,3,3)，壁速分别为 (0,−π/2,0)、(0,−π,0)。只验证运动学，不用于亚声速声源验收。

## 独立性与判据

[数据生成](p2a_fixture.py)给出网格、相对流速输入及编码场。[解析参考](p2a_reference.py)不导入生成器和求解器，直接用长方体半边长与四面体截距求面积、质心和外法向，以 x 轴分量公式恢复姿态和壁速。[校验程序](check_p2a.py)独立使用有向三角扇的面积矩和轴角旋转公式，比较每个顶点和质心、单位法向、面积、距离、壁速及其法向分量。R04 单独使用惯性流 0 和 (1/32,−1/16,3/32)，由相对流速转回绝对速度一次。

步号、身份、连接和保存的编码场值精确匹配。几何和运动学逐分量要求 |实测−参考| / max(1, |参考|) ≤ 1e−12。另验面及区域换序、同一面元列表倒序、时钟整体平移 10、轴上点、两桨独立整圈、非零初相位停转和同区共享桨毂。主例 96 条记录，物理量净载荷 3840 字节。桨毂附加试验 112 条，4480 字节。JSON 文本大小不计入该估算。

详见[任务书](../../Docs/fwh-task.md)、[验收台账](../../Docs/fwh-acceptance.csv)和[本次实测](P2A_results.md)。

## P2-B 文件对与 ParaView 实读

将 [fwh.xdmf](sample/fwh.xdmf) 和 [fwh.h5](sample/fwh.h5) 放在同一目录，打开前者。按时刻 2 → 0.5 → 1.5 → 1 → 2 切换。叶片保持零相位，选择 Cell 字段 density、velocity 或 pressure_fluctuation 查看变化。面元按面名和面内编号联合定位。

回归需要 Python 3.10+、NumPy、h5py 和带 NumPy 及两种 XDMF 读取器的 ParaView。将下方路径替换为本机 pvpython 或等效环境包装脚本。命令从仓库根目录执行。

```bash
python3 -B Tests/FWH/check_p2b.py --pvpython /path/to/pvpython
```

检查会复制交付样例并另行生成新文件对，在无关工作目录逐一回读，临时目录自动删除。单独导出时运行 `python3 -B Tests/FWH/write_p2b.py /tmp/fwh-p2b-example`，目标目录必须尚不存在。生成器只使用人工输入，实读时再与解析预期对照。版本、布局取舍和误差见[验证记录](P2B_results.md)。

## P2-C 独立 CPU 回放

使用 Python 3.10+、NumPy 和 h5py。独立运行时只需复制 [replay.py](../../Postprocess/FWH/replay.py) 和样例文件对，脚本可以与文件对分开放置。从仓库根目录可直接运行以下命令。

```bash
python3 -B Postprocess/FWH/replay.py Tests/FWH/sample/fwh.xdmf
```

程序从 XML 定位同目录 HDF5。搬迁时两文件一起移动，若修改 HDF5 名称须同步更新 XML 全部引用。无需原案例、STL、断点、观测点、ParaView 或 GPU。成功后标准输出给出 JSON，包含区域运动参数、积分面身份与面元数、首末步和时刻、样本数及逻辑内容 SHA-256。失败时退出码非零，诊断写到标准错误。样例的四帧合计 96 个样本，[预期摘要及验证记录](P2C_results.md)可用于交付复核。

离线调用可按帧取得实际数组。下面的示例从仓库根目录运行，输出前桨零相位面元 0 的质心、所在区域角速度和每帧绝对流速。

```python
from Postprocess.FWH.replay import read_frames

for frame in read_frames("Tests/FWH/sample/fwh.xdmf"):
    name = "front_blades"
    surface = frame.surfaces[name]
    motion = frame.motions[surface["attributes"]["region_id"]]
    print(frame.step, surface["geometry"]["centroid"][0],
          motion["angular_velocity"], frame.fields[name]["velocity"][0])
```

静态几何与运动信息跨帧共享，请只读使用。完整验收须迭代到结束，避免累积保存帧。执行 `python3 -B Tests/FWH/check_p2c.py` 进行搬迁、换序、解析对照及异常输入回归。测试所用解析表和人工输入仅供外部核对。

## P2-D 刚体运动与速度系

独立回放时将 [motion.py](../../Postprocess/FWH/motion.py) 与 [replay.py](../../Postprocess/FWH/replay.py) 放在一起。下面示例从仓库根目录运行，查看后桨面元 0 的瞬时质心、壁速和惯性系绝对流速。

```python
from Postprocess.FWH.motion import moving_surfaces
from Postprocess.FWH.replay import read_frames

for frame in read_frames("Tests/FWH/sample/fwh.xdmf"):
    for name, surface in moving_surfaces(frame):
        if name == "rear_blades":
            print(frame.time, surface.centroid[0],
                  surface.wall_velocity[0], surface.velocity[0])
```

`coordinates` 和 `vertex_velocity` 按顶点排列。`centroid`、`normal`、`area`、`wall_velocity`、`normal_velocity`、`velocity` 按面元排列。`normal_velocity` 是壁速在外法向上的有符号投影。面积和绝对流速与原帧共享，请只读使用。连接、密度与压力扰动继续从原帧按同名积分面取得。计算相对穿透速度时才将流速减去壁速。

运行 `python3 -B Tests/FWH/check_p2d.py` 验证双桨、同区桨毂、时钟与速度转换。每次只保留一对临时文件，详细结果见[验收记录](P2D_results.md)。

P2-E 至 G 的旧并行写入试验已归档。生产归档复验使用 P3、[联合断点](p5/check_joint.py)、[在线多域](p5/check_online.py)及[后处理交付](check_p6_delivery.py)。P2 离线人工样本显式标记 PortableExample 和 PORTABLE_ROWS_1，逐帧校验字段。

## P3 固定盒真实流场接入

本分支使用生产 `exaflow`。不再需要测试钩子或临时装配。下列示例针对三轴范围均为 [0,16]、单层 16³ 周期涡案例，运行前须有对应的 `package`。输出前缀相对于运行目录，父目录须已存在。

```ini
package.directory = package
fluid.kinematic_viscosity = 0.06
turbulence.model = laminar
wall.model = resolved
run.max_steps = 8
checkpoint.prefix = state
checkpoint.interval = 3
io.hdf5_driver = auto

surface_sampling.output = fwh
surface_sampling.interval_steps = 2
surface_sampling.envelope.type = permeable
surface_sampling.envelope.shape = box
surface_sampling.envelope.lower_corner = 6.25 6.5 6.75
surface_sampling.envelope.upper_corner = 9.75 9.5 9.25
```

先执行 `exaflow --check-config run.inputs`，通过后执行 `exaflow --config run.inputs`。`io.hdf5_driver` 仅接受 `auto` 和 `mpio`，均使用同步 MPIO。保留配套的 `fwh.h5`，直接打开 `fwh.xdmf`。回放入口为 `python3 -B Postprocess/FWH/replay.py /path/to/fwh.xdmf`。

- 未声明任何 `surface_sampling.*` 键时关闭。启用后必须指定无扩展名的输出前缀和至少一组具名包络参数。面名仅用字母、数字和下划线。复制最后四项并更改名字和几何即可添加第二个盒。所有面共用一组归档，禁止覆盖旧输出或与其他输出重名。
- `interval_steps` 默认为 1。`start_step` 默认为 1，`end_step` 默认不限制。均为正绝对粗步，闭区间内只采间隔的整数倍。例中采步 2、4、6、8。窗口内没有到期步的配置会被拒绝。若仿真在首个到期步前结束，不生成空归档。
- 长方体六面和圆柱两端盖就近对齐当地网格面。旧 `spacing` 输入必须被拒绝。每张面全部质心及八点支撑须在同一有效层。不同包络可位于不同层。预检核对掩码、跨层、边界、支撑和路径，输出行号、远端请求、批长及每帧字节数。预检不发布采样文件。
- 从上例步 3 恢复时，在新配置中加入 `restart.path = state_3`，将 `checkpoint.prefix` 改成 `next`，将 `surface_sampling.output` 改成 `continued`。其他采样参数保持一致。执行相同预检和运行命令。新文件先复制第 2 步，再重新生成第 4、6、8 步。即便旧作业已完成也不使用旧尾段。
- 断点记录父 H5 的绝对路径。恢复前保留它并保证所有进程可读。AA 断点、父 H5 和新子档均使用 MPIO，不读取旧分片。`FWH_BOX 1` 授权格式保持不变。可视化副本不能用于恢复。当前阶段不支持续算时改变采样配置、增删盒面或停用原有采样。普通未启用采样的断点沿用原格式。带 FW-H 授权的断点需使用支持该记录的求解器。

### 归档校验与独立修复

固定盒新文件在回放时自动核验内容。修复要求同版 `exaflow_fwh_pack` 在 PATH 中。遇到终点 XML 冲突时，停止原作业，保留断点及父 H5，执行 `python3 -B Postprocess/FWH/repair.py /case/state_16 --output /case/recovered`。只复制授权范围，禁止覆盖。修复输出使用同步 MPIO，详见[安装与修复说明](../../Docs/FWH-install.md#仅恢复已获授权的归档)。历史试验记录见 [P3 R1](P3_R1.md)。

### 生产回归

在仓库根目录使用 Linux、MPI、并行 HDF5、CUDA、C++17、Python 3.10 以上、NumPy、h5py 和带两种 XDMF 读取器的 ParaView。`SOLVER` 指向 `LBM_ENABLE_TEST_HOOKS=OFF` 的生产构建，`PREPROCESS` 指向对应 CPU 前处理，`PV` 指向 pvpython。以下六项顺序执行。

```bash
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B Tests/FWH/check_p3.py --preprocess "$PREPROCESS" --solver "$SOLVER"
python3 -B Tests/FWH/check_p3_archive.py --preprocess "$PREPROCESS" --solver "$SOLVER" --pvpython "$PV"
python3 -B Tests/FWH/check_p3_r0.py --preprocess "$PREPROCESS" --solver "$SOLVER"
python3 -B Tests/FWH/check_p3_r1.py --preprocess "$PREPROCESS" --solver "$SOLVER"
python3 -B Tests/FWH/check_p3_r2.py --preprocess "$PREPROCESS" --build "$BUILD" --hdf5 "$HDF5_ROOT" --cpu-amrex "$CPU_AMREX"
python3 -B Tests/FWH/check_p3_history.py --preprocess "$PREPROCESS" --build "$BUILD" --hdf5 "$HDF5_ROOT"
```

使用第二条命令的 `--compare-sampling` 可独立比较两次关闭采样与联合输出的平面、体场和 AA 数据。ParaView 验收仍须使用真实读取器。

第三条覆盖校验声明残缺或完全缺失时的拒收。第四条用独立脚本校验修复结果。

第四条可追加 `--conflict` 验证真实发布冲突。

第五条使用已构建 `exaflow` 的 CUDA 目录 `BUILD`、CPU 版 AMReX 安装前缀 `CPU_AMREX` 及并行 HDF5 安装前缀 `HDF5_ROOT`。测试需要 C++20、Open MPI 和 GNU ld。默认在 `BUILD/fwh-cpu` 独立配置 CPU 夹具，故障副本在 CUDA 构建目录单独链接，生产程序保持不变。见[归档与异常退出验收](P3_R2.md)。

R2 在双进程 CPU 恢复时注入私有子档标识属性写入失败，检查父档提交状态、子档和暂存目录。双卡测试分别在两个进程模拟数据刷新和提交标记刷新失败。第二次刷新实际完成后才返回错误，要求磁盘上虽有 4 帧，仍只能按旧断点授权恢复 2 帧，且无新完成标记或 XDMF 入口。

仅当 R2 与主 CPU 构建要求相同，才在[运行包候选](../../Tools/regression_selection.md#运行包候选)的 CPU 命令中使用 `build --with-r2 -j 8`。将 `PREPROCESS` 指向该构建目录中的 `exaflow_preprocess`，第五条命令追加 `--reuse-cpu`。复用前核对候选身份、两个依赖前缀及夹具摘要，不匹配即退出。夹具不安装进运行包。需要默认隔离配置时省略这两个选项。

第六条复用第五条的 CUDA 构建与并行 HDF5，检查 257 个段首、时钟跨块、单次读取和失败回收。历史读写、分块或校验策略变更另跑 [R3 性能矩阵](P3_R3.md)。

### P3-R4 集成复核

旧档仅可使用对应历史发行包离线处理。新版本从重新前处理的初态开始。

四卡复测须在四张卡均可用时单独运行，覆盖两卡断点的奇偶步恢复。

```bash
python3 -B Tests/FWH/check_p3_archive.py --preprocess "$PREPROCESS" --solver "$SOLVER" --compare-sampling
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 -B Tests/FWH/check_p3.py --preprocess "$PREPROCESS" --solver "$SOLVER" --restart-four
```

常规安装提供求解器。独立恢复需另取同版 `Postprocess/FWH/repair.py` 与 `replay.py`、`mpio.py`，放在同一目录。另需同版 CPU 安装的 `exaflow_fwh_pack`，参见[安装与修复](../../Docs/FWH-install.md#仅恢复已获授权的归档)。P2-G 文件协议示例包不含求解器与断点修复工具。工作站复验清单及限制见 [R4 集成记录](P3_R4.md)。

### P4 静止固壁

静止固壁与固定盒混合恢复见 [P4 实测与复现](P4.md)。[独立交付复核](P4_R5.md)及[用户说明](../../Docs/FWH-P4.md)。声学联调在含独立 FW-H 工具的开发树单独选测。

[P4-R0 真实 EB2 隔侧误采回归](P4_R0.md)使用隔离测试程序。默认严格模式是验收依据，已知缺陷复现模式只用于核对旧候选。

[P4-R1 可见支撑与权重预计算](P4_R1.md)已通过严格隔离、槽底遮挡、异常样本保护和原生质心对照。含固壁的续算不能混用 R0 与 R1 重构历史。

[P4-R2 点序与授权](P4_R2.md)覆盖原包对照、重新分块、双实体与盒面混合、空所有者、2→4 卡续算、独立修复、异常内容及双读者跳帧。执行 `python3 -B Tests/FWH/check_p4_r2.py <preprocess> <exaflow> <pvpython>`，需四卡。旧固壁布局仅供独立读取。

[P4-R3 单体、双体及混合面性能](P4_R3.md)按 `fwh-p4-r3` 独立选测。使用同一双体案例包比较关闭、单体、双体和混合面，按面核对 8 帧逻辑数组。耗时与内存只作诊断。[历史基线](P4_R3.json)使用 `wall`、`top` 和 294 片包络，当前夹具使用 `lower`、`upper` 和 4704 片包络。逐位对照时，在同一平台用当前脚本和待比较的基线程序先运行一遍，保存标准输出为 JSONL，再用相同参数和 `--reference 基线.jsonl` 核对候选。保留旧记录供历史版本复现。

[P4-R4 独立几何、流场重构与载荷复核](P4_R4.md)按 `fwh-p4-r4` 选测。程序只在临时目录生成五套案例。使用 `p4_r0_fixture.py --r4` 生成专用测试副本，与生产程序分开构建。默认不带 `--r4` 时仍生成 R0 隔离副本。详见[三档原始数值](P4_R4.json)。

## P5 旋转固壁

将 `CPU_AMREX` 设为 CPU 版 AMReX 安装前缀，执行 `bash Tests/FWH/p5/supports.sh`。该脚本用 1、2 个进程检查主机端容量边界。合成计数覆盖锁页用量恰好达限、超限、地址溢出及空所有者同步拒绝，无需分配对应规模的数组。CPU 构建按地址上限检查，专用显存总量与首帧可用空间还需在 GPU 求解器上验证。

[历史独立候选](P5_F4.md)及 P5_candidate.sha256 仅用于[对应封存版本的核验脚本](https://github.com/EITAeroacoustics/LBM3D/blob/exaflow-fwh-p5-20261218/Tests/FWH/p5/check_candidate.py)，当前集成树使用本轮制品清单。普通包绑定见 [C3](P5_C3.md)，核心多域在线发布见 [C6](P5_C6.md)。[C3.1](P5_C31.md)仅作历史记录。当前夹具用两个 V25 叶片包生成独立周期域，在第 2、4 步写入并重读联合断点。运行 `python3 -B Tests/FWH/p5/check_online.py --preprocess "$PREPROCESS" --owner "$BUILD/fwh_joint_case" --with-joint`，复用两份包，覆盖单域与双域对照、两卡转四卡及异常退出恢复。J1 单列完整耦合在线验收。旧隔离运行器不在交付范围内。

## 平壁 LES 与 FW-H 联合回归

使用含基准案例的 CPU 前处理器和关闭测试钩子的生产求解器。选测任务为 `fwh-planar`。

```sh
CUDA_VISIBLE_DEVICES=0,1 python3 -B Tests/FWH/check_planar_les.py --preprocess "$PREP" --solver "$SOLVER"
```

48×16×24 通道运行 5 步，在第 3 步从 1 卡切到 2 卡。对照默认分子路径与显式零系数的状态及断点身份、显式同格反射身份、平壁插值在开关采样前后的 AA 数据和 5 帧可穿透面数据。检查平面及体场发布、实际壁面剪切和剖面日志，以及模型参数或扩展不匹配的拒绝路径。非默认参数仅用于测试身份校验。

## I0～I6 输入及分级预检回归

- `check_p3_archive.py` 和 `check_p4_mixed.py` 覆盖形状、实体自动判型，显式类型与形状冲突、对齐后重合、空窗口、容量报告及真实归档恢复。
- `check_p6_stability.py` 和 `check_p6_shared.py` 覆盖必填 `reference.velocity`、旧键拒绝、组合限制、读取批长和时间轴异常。动态场尾帧损坏由正式运行拒绝，配置预检不对动态场内容作保证。
- `check_p6_delivery.py` 在独立安装目录核对固定面和旋转面的预检接收窗与正式输出。固定面允许直接频点，旋转面生产作业只输出时迹。给出求解器和前处理程序后还会核对真实静止壁面归档修复与声压结果。

## 独立声学工具交付

在仓库根目录执行以下命令。`PY` 指向[安装指南](../../Docs/FWH-install.md)规定的独立 Python 环境。默认生成 `exaflow-fwh.tar.gz`，解包目录为 `exaflow-fwh/`。请另存每次制品及其摘要，打包程序不会覆盖已有文件。

```sh
sha256sum -c Tests/FWH/exaflow-fwh.sha256
python3 -B Tools/package_fwh.py
sha256sum exaflow-fwh.tar.gz
python3 -B Tests/FWH/check_p6_delivery.py --python "$PY" --archive exaflow-fwh.tar.gz
```

联调时追加 `--preprocess "$PRE" --solver "$SOLVER"`，两者分别指向生产前处理器和求解器。示例的 CSV 行数用于记录交付结果，物理精度按独立解析验证判定。

查阅[模型及参数手册](../../Docs/FWH.html)、[安装与恢复](../../Docs/FWH-install.md)、[正式定版记录](../../Docs/FWH-P6-release-review.md)和[解析验证](P6.md)。常规工程回归、数值参考、安装验收和 P4 联调分开执行。安装验收带实机参数时已经包含 P4 零信号对照和断点恢复，不再重复调度。

I4～I5 改动路径、观测点、频率或记录时，运行 check_p6_stability.py、check_p6_shared.py 和 check_p6_delivery.py。检查同名冲突与缺件、重复坐标、首帧到面距离、逐点窗交集、频点与 CSV 一致性，并从另一目录预检两个安装示例。

I6 命名规则变更选测 check_p4_mixed.py、p5/check_c3.py、check_p6_stability.py、check_p6_shared.py 和 check_p6_delivery.py。覆盖重复绑定、包络同名、拒绝旧别名及续算改名、换序与跨分区恢复、匿名单体、旋转实体及逐面与联合结果冲突。
