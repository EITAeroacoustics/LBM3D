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

## P2-E CPU MPI 分区与人工断点续写

需要 Python 3.10+、NumPy、h5py、同套 Open MPI 的 `mpicxx` 与 `mpiexec`、C++17 及配套 Parallel HDF5。以工作站已验证的 Open MPI 4.1.2 和 Parallel HDF5 1.14.6 为例，传入含 `include` 和 `lib` 的安装前缀。Python 仅处理小型描述信息、测试调度和独立验算，允许使用串行 h5py。

```bash
python3 -B Tests/FWH/check_p2e.py --hdf5 /path/to/parallel-hdf5
```

[驱动脚本](check_p2e.py)在临时目录编译[人工并行写入试验](p2e_mpi.cpp)，顺序运行 1、2 和 4 个 CPU 进程。每个输出前缀仅含文件对，人工断点记录单独存放。结束后自动清除临时目录。以 `PASS P2-E` 和零退出码确认完成。每个任务输出一行 JSON，`ranks` 按进程依次记录本地采样点数、写入首行、写入行数、每帧跨进程发送行数、静态几何字节、复制及追加的字段字节，最后三列是对应阶段的秒数。空进程首行占位为 0。`source` 和 `output` 分别按 XML、HDF5 顺序给出文件摘要。

[验证报告](P2E_results.md)说明人工授权的范围、反例和计时口径。此脚本只适用于冻结的四面人工试验，不能用于恢复实际仿真。

## P2-F 固定批长的资源与写入测量

沿用 P2-E 环境，另需 Linux `/proc/self/status` 和同一 HDF5 前缀下的 `bin/h5stat`。在单台主机上运行。输出路径应尚不存在。默认一轮，使用以下命令按正序和逆序各跑一轮。

```bash
python3 -B Tests/FWH/check_p2f.py --hdf5 /path/to/parallel-hdf5 --rounds 2 --output /tmp/p2f-ranks.csv
```

[测量脚本](check_p2f.py)固定批长为两帧，组合 24 或 96 个面元、4 或 40 帧以及 1、2、4 个 CPU 进程。四进程额外检查一个空进程。每项写出一对临时文件并独立回读，随后删除。每轮共 16 项、44 条进程记录。完整通过才生成 CSV。测量入口只接受上述微型人工矩阵。

- `repeat,cells,frames,ranks,active,rank` 确定轮次、规模、总进程数、非空进程数及进程号。`local` 是每帧本地点数，`samples,sent_rows,segments,written_b` 为全程样本数、跨进程发送行数、非空字段写段数和净字段字节。`geometry_local_b` 为本地静态数组字节。
- `batch_b,scratch_b` 是有序批缓存和临时收发或打包数组的最大容量。`cache_b` 是提交后观测到的最大 HDF5 元数据缓存。`rss_start_kib,rss_peak_kib` 是打开文件前的 RSS 与关闭后的进程高水位，单位 KiB。
- 时间字段以秒计。`exchange_s` 为阻塞重排调用，`arrival_lag_s` 为各批从本进程就绪到最后一个进程就绪的时间差之和。`fields_s` 含字段对象操作及 `slice_s` 数据写段，`clock_s` 为时间轴，`commit_s` 为批次刷新与更新计数。`append_s` 包含这些追加阶段，`close_s` 含完成标志和关闭，`writer_s` 覆盖 MPI 端打开到关闭。
- 从 `prep_s` 起为同一作业重复记录的全局量，统计时每个作业只取一次。包括描述信息预建、独立 XML 发布耗时和内存、三类原始数据字节、HDF5 元数据、跟踪空闲及未归类空间、两文件大小和数据集数。`_b` 表示字节。

[逐进程记录](P2F_ranks.csv)和[验证报告](P2F_results.md)保留两轮结果。计时边界、波动和单机限制见报告。

## P2-G 文件协议移交

从仓库根目录生成 `EXAFLOW_FWH_V1` 移交包 1.0.0，使用不存在的输出文件路径及本机实际的依赖路径。以下命令复用 P2-B 的 ParaView 环境与 P2-E 的 MPI 环境。

```bash
python3 -B Tests/FWH/check_p2g.py --output /tmp/EXAFLOW_FWH_V1-1.0.0.zip \
  --pvpython /path/to/pvpython --hdf5 /path/to/parallel-hdf5
```

[打包脚本](check_p2g.py)只收录明确列出的文件，在临时目录生成候选 ZIP，解压后从无关工作目录运行包内复验。整套检查通过后才复制出已测试的原始 ZIP，并输出其 SHA-256。生成和复验均不需要原求解器。包中保留相对模块路径，以下三个文件移至解压根目录。

- [使用说明](v1/README.md)包含独立 CPU 读回、瞬时运动及完整复验命令。
- [文件协议](v1/PROTOCOL.md)给出版本、路径、数组类型、参考系、身份和发布约定。
- [预期摘要](v1/expected.json)对应冻结的双桨人工文件对。

交付时核对 ZIP 摘要，解包后按包内说明执行 `--verify`。检查范围见[P2-G 记录](P2G_results.md)。更新协议或交付文件时应重建并复验，保留已移交版本的摘要。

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
checkpoint.hdf5_driver = mpio

surface_sampling.output = fwh
surface_sampling.interval_steps = 2
surface_sampling.envelope.type = permeable
surface_sampling.envelope.shape = box
surface_sampling.envelope.lower_corner = 6.25 6.5 6.75
surface_sampling.envelope.upper_corner = 9.75 9.5 9.25
```

先执行 `exaflow --check-config run.inputs`，通过后执行 `exaflow --config run.inputs`。完成后打开 `fwh.xdmf`。回放入口为 `python3 -B Postprocess/FWH/replay.py /path/to/fwh.xdmf`。

- 未声明任何 `surface_sampling.*` 键时关闭。启用后必须指定无扩展名的输出前缀和至少一组具名包络参数。面名仅用字母、数字和下划线。复制最后四项并更改名字和几何即可添加第二个盒。所有面共用一对文件，禁止覆盖旧输出或与其他输出重名。
- `interval_steps` 默认为 1。`start_step` 默认为 1，`end_step` 默认不限制。均为正绝对粗步，闭区间内只采间隔的整数倍。例中采步 2、4、6、8。窗口内没有到期步的配置会被拒绝。若仿真在首个到期步前结束，不生成空归档。
- 长方体六面和圆柱两端盖就近对齐当地网格面。旧 `spacing` 输入必须被拒绝。每张面全部质心及八点支撑须在同一有效层。不同包络可位于不同层。预检核对掩码、跨层、边界、支撑和路径，输出行号、远端请求、批长及每帧字节数。预检不发布采样文件。
- 从上例步 3 恢复时，在新配置中加入 `restart.path = state_3`，将 `checkpoint.prefix` 改成 `next`，将 `surface_sampling.output` 改成 `continued`。其他采样参数保持一致。执行相同预检和运行命令。新文件先复制第 2 步，再重新生成第 4、6、8 步。即便旧作业已完成也不使用旧尾段。
- 断点记录父 H5 的绝对路径。恢复前保留它并保证所有进程可读。已发布文件对可一起搬迁用于回放，搬迁并不会更新旧断点中的路径。当前阶段不支持续算时改变采样配置、增删盒面或停用原有采样。普通未启用采样的断点沿用原格式。带 FW-H 授权的断点需使用支持该记录的求解器。

### 归档校验与独立修复

固定盒新文件在回放时自动核验内容。旧档显示 `structure-only`。遇到终点 XML 冲突时，停止原作业，保留断点及父 H5，执行 `python3 -B Postprocess/FWH/repair.py /case/state_16 --output /case/recovered`。只复制授权范围，禁止覆盖。见[使用要求和实测](P3_R1.md)。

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

可另传 `--baseline /path/to/previous/exaflow` 取代第二条中的 `--pvpython`，单独比较旧程序、关闭采样、同时写普通科学场三条路径。验收以六条必测命令退出码为零及两个 ParaView 读取器真实返回数据为准。测试工作目录自动清除。见[生产验证记录](P3_production.md)。

P3 定版复验时，第三条追加 `--old-core "$CORE_BEFORE_SAMPLING" --previous "$PRE_INTEGRATION"`，第四条追加 `--old-reader "$V1_REPLAY" --conflict`。另核对旧布局迁移、混合字段拒绝及四卡专项。修订前 P3 程序缺失，未实测 `--legacy`，批准的替代组合见[定版审查](P3_integration.md)。

第四条追加 `--old-reader /path/to/R0/replay.py --conflict` 可验证旧读者和真实发布冲突。默认测试用固定哨兵复现冲突后状态。

第五条使用已构建 `exaflow` 的 CMake Unix Makefiles 目录 `BUILD`，CPU 版 AMReX 安装前缀 `CPU_AMREX` 及并行 HDF5 安装前缀 `HDF5_ROOT`。测试需要 C++20、Open MPI 和 GNU ld。它在临时目录链接故障副本，不修改生产程序。R2 对照另执行第二条的 `--baseline` 模式，使用同输入版本的 R1 生产程序。见[归档与异常退出验收](P3_R2.md)。

第六条复用第五条的 CUDA 构建与并行 HDF5，检查 257 个段首、时钟跨块、单次读取和失败回收。历史读写、分块或校验策略变更另跑 [R3 性能矩阵](P3_R3.md)。

### P3-R4 集成复核

第三条同时检查混合校验字段拒绝和人工旧布局向带校验归档迁移。缺少历史程序时，仍可用 `--old-core "$CORE_BEFORE_SAMPLING"` 单独复测普通断点。此项不能替代旧采样程序双向互读。第四条把回放、修复脚本复制到独立目录，并比较迁移后的逻辑摘要。`--old-reader` 可指向原始 P2-G 移交包解压出的 `Postprocess/FWH/replay.py`。

集成后，平面与体场的配置统一采用无扩展名的输出前缀。用同一主线输入对照旧核心，在第三条另加 `--previous "$PRE_INTEGRATION"` 可同时核对集成前 R4 的带校验断点。实际四卡复测须在四张卡均可用时单独运行第二个命令。该命令仅在读取两卡断点时启动四卡任务，L0、L1 各验证奇偶步。

```bash
python3 -B Tests/FWH/check_p3_archive.py --preprocess "$PREPROCESS" --solver "$SOLVER" --baseline "$CORE_BEFORE_SAMPLING"
CUDA_VISIBLE_DEVICES=0,1,2,3 python3 -B Tests/FWH/check_p3.py --preprocess "$PREPROCESS" --solver "$SOLVER" --restart-four
```

常规安装提供求解器。独立恢复需另取同版 `Postprocess/FWH/repair.py` 与 `replay.py`，放在同一目录。P2-G 文件协议示例包不含求解器与断点修复工具。工作站复验清单及限制见 [R4 集成记录](P3_R4.md)。

### P4 静止固壁

静止固壁与固定盒混合恢复见 [P4 实测与复现](P4.md)。[独立交付复核](P4_R5.md)及[用户说明](../../Docs/FWH-P4.md)。声学联调在含 P6 的开发树单独选测。

[P4-R0 真实 EB2 隔侧误采回归](P4_R0.md)使用隔离测试程序。默认严格模式是验收依据，已知缺陷复现模式只用于核对旧候选。

[P4-R1 可见支撑与权重预计算](P4_R1.md)已通过严格隔离、槽底遮挡、异常样本保护和原生质心对照。含固壁的续算不能混用 R0 与 R1 重构历史。

[P4-R2 点序与授权](P4_R2.md)覆盖原包对照、重新分块、双实体与盒面混合、空所有者、2→4 卡续算、独立修复、异常内容及双读者跳帧。执行 `python3 -B Tests/FWH/check_p4_r2.py <preprocess> <exaflow> <pvpython>`，需四卡。旧固壁布局仅供独立读取。

[P4-R3 单体、双体及混合面性能](P4_R3.md)按 `fwh-p4-r3` 独立选测。使用同一双体案例包比较关闭、单体、双体和混合面，按面核对 8 帧逻辑数组。耗时与内存只作诊断，逐位比较可引用[同平台基线](P4_R3.json)。

[P4-R4 独立几何、流场重构与载荷复核](P4_R4.md)按 `fwh-p4-r4` 选测。程序只在临时目录生成五套案例。使用 `p4_r0_fixture.py --r4` 生成专用测试副本，与生产程序分开构建。默认不带 `--r4` 时仍生成 R0 隔离副本。详见[三档原始数值](P4_R4.json)。

## P5 旋转固壁

按[独立复审与复现步骤](P5_F4.md)检查 SDK、安装版及选测清单。普通包绑定见 [C3](P5_C3.md)，核心多域在线发布见 [C6](P5_C6.md)。[C3.1](P5_C31.md)使用已封存的真实流场。J1 单列完整耦合在线验收。旧隔离运行器不在交付范围内。

## 平壁 LES 与 FW-H 联合回归

使用含基准案例的 CPU 前处理器和关闭测试钩子的生产求解器。选测任务为 `fwh-planar`。

```sh
CUDA_VISIBLE_DEVICES=0,1 python3 -B Tests/FWH/check_planar_les.py --preprocess "$PREP" --solver "$SOLVER"
```

48×16×24 通道运行 5 步，在第 3 步从 1 卡切到 2 卡。对照默认分子路径与显式零系数的状态及断点身份、旧同格反射、平壁插值在开关采样前后的 AA 数据和 5 帧可穿透面数据。检查平面及体场发布、实际壁面剪切和剖面日志，以及模型参数或扩展不匹配的拒绝路径。非默认参数仅用于测试身份校验。

## I0～I6 输入及分级预检回归

- `check_p3_archive.py` 和 `check_p4_mixed.py` 覆盖形状、实体自动判型，显式类型兼容与冲突、对齐后重合、空窗口、容量报告及真实归档恢复。
- `check_p6_stability.py` 和 `check_p6_shared.py` 覆盖必填 `reference.velocity`、旧键拒绝、组合限制、读取批长和时间轴异常。动态场尾帧损坏由正式运行拒绝，配置预检不对动态场内容作保证。
- `check_p6_delivery.py` 在独立安装目录核对固定面和旋转面的预检接收窗与正式输出。固定面允许直接频点，旋转面生产作业只输出时迹。给出求解器和前处理程序后还会核对真实静止壁面归档修复与声压结果。

## P6 独立声学后处理

查阅[模型及参数手册](../../Docs/FWH-P6.html)、[安装与恢复](../../Docs/FWH-P6-install.md)、[正式定版记录](../../Docs/FWH-P6-release-review.md)和[解析验证](P6.md)。常规工程回归、数值参考、安装验收和 P4 联调分开执行。安装验收带实机参数时已经包含 P4 零信号对照和断点恢复，不再重复调度。

I4～I5 改动路径、观测点、频率或记录时，运行 check_p6_stability.py、check_p6_shared.py 和 check_p6_delivery.py。检查同名冲突与缺件、重复坐标、首帧到面距离、逐点窗交集、频点与 CSV 一致性，并从另一目录预检两个安装示例。

I6 命名规则变更选测 check_p4_mixed.py、p5/check_c3.py、check_p6_stability.py、check_p6_shared.py 和 check_p6_delivery.py。覆盖重复绑定、包络同名、旧别名续算及改名拒绝、换序与跨分区恢复、匿名单体、旋转实体及逐面与联合结果冲突。
