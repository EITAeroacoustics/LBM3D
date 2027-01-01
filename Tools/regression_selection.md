# 按改动选择回归测试

按照 [BE 选测规则](../Docs/BE-review.md)先做本地检查，再安排工作站任务。球体测试遵守[全阶段 D96 上限](../Docs/LBM-project-constraints.md#测试范围与资源限制)，执行参数见[球体规模](#球体规模)。

验收使用默认 Python 模式或 `PYTHONOPTIMIZE=0`。依赖断言的入口在 `-O` 和 `-OO` 下拒绝运行。复用结果前核对解释器设置，无法确认时重跑受影响的子项。

## 默认分区下的选测

按[默认分区原则](../Docs/LBM-project-constraints.md#默认分区)核对实际启动参数。保留显式接口契约和非法输入检查。不能按默认分区执行的子项记录为待适配、待验证，保留原判据。

- 手动运行 T75、T76、T77、T81、T83 时加 `--default-mapping-only`，保留原有进程数矩阵。T77 回读也使用默认分区。
- T71 和选测器列出的 `T71-les` 均须显式选择子项。检查静止和输运时加 `--only rest --only transport`，保留原有模型参数。省略 `--only` 会进入分区比较。单列未执行的 `mapping` 子项。用户配置测试同样须核对显式设置。
- [T76 五层 D96](../Source/README.md#静态分区的专项验证)先核对实际块归属和通信，再独立计时三次。只诊断时可追加 `--profile-only 层数`。两种用法均须指定 `--default-mapping-only`，否则进入历史多分区流程。

## 后端和多格式整场输出

CPU 与 CUDA 的同源执行、地址借用和归约探针见 [BackendProbe](../Tests/Core/BackendProbe.md)。探针不能替代 AA、IBM 和多卡通信验收。涉及 CPU 求解路径时，按[求解器对照步骤](../Tests/Core/BackendProbe.md#mpiopenmp-求解器)在独立构建上复测 T08、T11、安装消费及改动涉及的计算和恢复路径。

`grid-formats` 使用默认分区 T67 包、生产求解器和独立 CPU 目标 `read_grid_formats`。使用全新输出目录。默认构建检查 Plotfile、未启用 CGNS 时的拒绝路径和对照 HDF5。两端都按[科学输出说明](../Source/ScientificOutputDesign.md)启用 CGNS 时，在前两个命令末尾追加 `--cgns`。第一项默认从两秩恢复为四秩，只有两卡时用 `--two-gpu` 从两秩恢复为一秩。

```sh
python3 -B Tests/Core/grid_formats.py "$solver" "$reader" "$package" "$work/formats"
python3 -B Tests/Core/grid_publish_failure.py "$solver" "$package" "$work/collision"
pvpython Tests/Core/read_grid_paraview.py "$snapshot" "$plot_series" "$cgns_series"
```

第三项独立读取同一时刻的整场快照和相应新格式目录，未构建 CGNS 时省略最后一个参数。需要 pvpython 可导入 h5py、NumPy 和项目测试依赖。官方 C++ 接口回读和可视化工具验收分列，检查格心场、物理时间、覆盖和坐标。故障试验在首帧后制造路径冲突或多余的 CGNS 分片，须保留已存在文件且不得发布完成标记。

同一目录的 `center_y.h5`、`center_z.h5`、`volume.h5` 可用 `python3 -B Tests/Core/T80_scientific_series.py --compare-planes DIR [DIR ...]` 复查。按层定位切面原生格，逐帧比对物理量与静态掩码，只读涉及的切片。`grid-formats` 已在起步和恢复目录调用。对案例包和断点文本头容量防护，单独执行 `python3 -B Tests/Core/T83_package_contract.py "$preprocess" "$solver" --oversized-metadata`。此项在私有临时目录创建稀疏文件，须使用已具备广播保护的求解器。

## 静止外形风洞

`additional` 列出需另行执行的检查。只改报告时无需重新推进流场。使用 `--core-only` 会排除这些专项，不能据此判定风洞验收。

| 选择项 | 最小检查 |
|---|---|
| `p0-unit` | `python3 -B -m unittest discover -s Tools/AcousticTunnel`，只用标准库 |
| `p0-report` | 在历史副本上运行候选 `report.py` 与 `view.py`。仅齐备对照时加 `--full`，比较 JSON、CSV 和图中位置 |
| `p0-run` | [独立复跑](../Docs/P0.7-independent-replay.md)，核对实际运行版本 |
| `p0-substeps` | 核对完整细步证据和版本，仅按[诊断步骤](AcousticTunnel/README.md#开发验证专用)补缺 |
| `p0-evidence` | 核对原始记录、清单和程序来源，保持原件只读 |

## 回归收尾清理

构建和回归均在授权工作站收尾。自动处理按作业清单触发，权限限于该作业管理的产物。尚未接入自动收尾的入口由执行者在同一批次按下列步骤补做并记录缺口。

### 建立清单与空间预检

- 作业开始时登记批次、负责人、候选提交及未提交差异摘要、构建配置、依赖、独立输出根目录和共享输入。生成时记录相对路径、用途、大小、内容摘要和最后使用方。复用现有构建和测试记录，避免为每次增量编译复制整棵目录。
- 开始构建或大规模写出前，核对工作区及归档区可用空间，计入峰值输出、归档临时空间和恢复验证用量。同一文件系统不重复计算余量。空间不足时先处理本批可回收项，仍不足就暂停新增大文件并报告，禁止扩大清理范围。

### 历史构建自动归档

1. 切换候选、替换已验程序前，先核对旧制品是否仍供回归、性能对照或交付使用。仍在使用的构建保留原位，后续任务改用隔离目录。替换已验构建前自动归档，完成校验、试恢复和索引发布后才可覆盖。失败时保留原件，新构建改用隔离目录。构建退役或分支收口时复查清单，最后一个使用方释放后补归档遗漏项。
2. 需要精确复现的可执行程序、配套库和必要的设备链接产物按匹配配置成组保存。记录源码身份、编译器、AMReX 及其他依赖、编译和链接选项、构建命令、文件权限、原路径和 SHA-256。保留可检索的索引与恢复命令。字节相同的制品复用已核验归档，只增加来源记录。可重建的中间对象、缓存和重复副本只留必要的重建记录。
3. 在授权目录内先写临时压缩包，逐文件回读并核对大小和摘要。在全新目录试恢复代表性程序及依赖，核对摘要和权限后再发布索引。重试沿用已验证记录，不覆盖已有归档。归档、校验或恢复失败时保留原件和日志，标记收尾未完成。

### 回归结束与安全清理

1. 最后一个依赖任务完成后，先完成逐位对照、独立回读和恢复检查中适用的项目，保存输入、复现命令、环境、日志、判据、结果摘要及失败证据。多文件输出按完整数据集处理。失败或中断也要登记现场，复现所需文件保留至问题关闭。
2. 只清理清单内已验归档的退役构建原件、确认可重建的冗余中间产物和验证结束的临时输出。从最终核对至删除完成全程持有互斥锁，构建目录沿用原有构建锁。无法确认独占时暂留。锁内再次核对归属、路径、文件身份、运行进程和后续引用。路径越界、链接指向不明、内容变化或仍在使用时跳过并记录。不得按扩展名、目录名或年龄跨作业批量删除。
3. 保留当前可复用构建、共享依赖、用户输入、有效断点、冻结制品、工程结果、原始验收证据、已有归档和其他工作树资源。没有归属清单的历史目录仅列清单，另行确认后处理。
4. 报告归档位置与校验结果、清理数量、归档新增占用、清理前后可用空间和暂留原因。区分删除量与磁盘净变化。无可清理项也要注明。暂留项登记负责人和复查条件，在下次构建或分支退役前复核。

## 按验收等级调度

按 [H11](../Docs/LBM-development-standard.md#h11-分级测试与验收)选择本次需要支持的结论。选择器只列计划。验收等级由 `tier` 表示，L0～L4 表示检查内容，T08 等是既有案例号。为兼容旧记录，差异选测的 `profile` 仍为 `quick`，完整清单为 `release`。实际窗口以 `arguments` 和专项命令为准。

| 参数 | 调度行为 |
|---|---|
| `--tier T0` | 只核对说明。触发脚本、资产校验、未知路径、待验项或复验记录时拒绝降级 |
| `--tier T1`（默认） | 按差异执行开发自测。命中 T08、双端冒烟和 T84 时用短窗 |
| `--tier T2` | 核对受影响的模块、调用方与交付路径。命中的 T08 和双端冒烟取 0/10/11 步，T84 从第 5 步恢复至第 10 步。T24 保留一个流经时间，分层百步列入延后项 |
| `--tier T3` | 在受影响范围内加长命中的 T24 至 12000 步，恢复命中的分层百步和曲壁 64 步对照。按阶段承诺另核对独立参考、恢复和工程证据 |
| `--tier T4` | 等同 `--release` 或 `--full`。列出完整定版清单，不接受差异范围。定版须另获明确授权 |

```sh
python3 -B Tools/plan_regression.py --tier T2 --base "$BASE" --explain
python3 -B Tools/plan_regression.py --tier T3 --manifest "$MANIFEST" --review "$REVIEW" --json
```

所有等级都须核对实际差异、依赖、资源授权和未结失败。先复现原失败窗口，再核对完整判据。已知长程风险用 `--review` 补测，不等下一等级。未知路径列为待验证，资源不足时保留未完成的原矩阵。历史脚本和数据见[退役测试的追溯](../Docs/Archive/README.md#退役测试的追溯)。

独立 T08、T84、T24 的长短窗终点、恢复点或场景不同。`failed` 命中时，`replay_arguments` 列出短窗参数，T24 的空列表表示默认 960 步。若原失败发生在短窗或窗口不明，先按原卡数和输入用独立输出目录复验该窗，再按 `arguments` 做完整检查。已确认仅长窗失败时直接复验长窗。待验证项须先解除阻断。双端冒烟不能抵扣原独立矩阵。

## 两种入口

默认 `quick` 用于支线和研究，只测差异相关路径。显式 `--release` 用于正式定版，逐项核查交付范围内的全部证据。`--full` 与 `--release` 等效。两者均只生成计划，不会自动启动计算或审查智能体。静态核心加 `--core-only`，关闭动网格、湍流与壁面函数。开发模型本身时应包含相应专项。

| 层级 | 支线开发或研究 | 正式定版 |
|---|---|---|
| L0 静态与预检 | 关联单测、格式、模块依赖和参数预检。纯文档只核对引用 | 核查源码清单、依赖、独立构建和安装 |
| L1 快速回归 | 只跑改动入口，检查最早可观测事件和必要奇偶步 | 核对完整默认入口及跨模块组合 |
| L2 模块专项 | 按受影响的不变量补逐位、守恒、解析、传播、跨分区或读回验证 | 全部交付模块逐项核对，补证据缺口 |
| L3 并行与资源 | 仅影响热路径、分区、显存或 I/O 时选相关档。T16 诊断优先 256 | UCX 三档强弱扩展，T74、T76、T81 与并行 I/O，128 效率仅参考 |
| L4 长窗与交付 | 常规迭代跳过晚发漂移。已发现的长程缺陷仍需复现 | 检查晚发漂移、分层百步、隔离交付、真实断点续算及后处理 |

层级按目标选择，无需逐层累加执行。改配置先查解析与实际映射，改边界只测有关的面、棱、角和响应，改 Halo 必须保留非对称 rank 和链路验证。修改 AA 映射仍需 1000 步参考。仅研究的物理模型、集群可靠性和工程物理验收独立记录。

| 目标 | T1 开发自测 | T4 定版核查 |
|---|---|---|
| T08 初态、AA 奇偶步及跨卡摘要 | `--quick` 取 0/2/3 | 默认 0/10/11，安装验证器继续使用默认窗口 |
| T24 高来流 | 默认 960 步，对应 96 格、每步 0.1 格的一个流经时间 | `--release` 直接跑 12000 步。保留低黏度 200 步、交线、瞬态和单卡与四卡逐位对照 |
| T84 观察者 | `--quick` 第 3 步恢复至第 6 步 | 默认第 5 步恢复至第 10 步 |
| T30 分层百步 | `long` 列入 `deferred`，其他关联精度及位级检查照常 | 核对 `long` 和全细对照 |
| T16 性能 | 需要时测关联档 | 1/2/4 卡各预热 10 步，取第 11～30 步平均，三轮交错取中位数。旧 10+50 只供历史查阅 |

T14 保留原收敛窗口。按计划的 `arguments` 将参数传给对应脚本，`profile` 标识模式。快测结果不能抵扣完整判据，长时漂移须另行复现。复用与缺口按 [BE 证据要求](../Docs/BE-review.md#检查与结论)记录，计时另核对设备与独占，已合并功能须核对联合路径。定版按[检查表](stabilization_workflow.md#软件定版检查表)逐项记录，只重跑失效项、证据缺口和未验的最终交付链路。

## 开发测试入口

两个生产程序与独立计时验证程序每次只接受一份用户配置。对照测试使用构建目录内的独立程序，直接加载 AMReX 固定布局、AA 状态流和测试钩子。测试程序复用对应构建的全部应用对象及库，仅替换参数入口，不随产品安装。每个构建目录只需一次构建，所有案例复用。

```sh
python3 Tools/incremental_build.py "$CPU" exaflow_preprocess lbm3d_preprocess_contract
python3 Tools/incremental_build.py "$GPU" exaflow lbm3d_solver_contract
python3 Tools/incremental_build.py "$TEST" exaflow lbm3d_solver_contract
python3 Tests/Core/installed_cases.py "$EXAFLOW_ROOT/bin/exaflow_preprocess" \
  "$EXAFLOW_ROOT/bin/exaflow" "$EXAFLOW_ROOT/share/exaflow" \
  --reference "$CPU/lbm3d_preprocess_contract" "$GPU/lbm3d_solver_contract"
```

- `CPU`、`CPU_SOLVER`、`GPU` 分别指前处理、MPI/OpenMP 求解和生产 CUDA 求解构建目录。`CPU_TEST` 和 `TEST` 分别指启用测试钩子的 MPI/OpenMP、CUDA 求解构建目录。各用独立目录和匹配的 AMReX 依赖。
- `--build-for backend-smoke` 分列前处理和两个求解目标。设置新的 `BACKEND_RUN` 目录及已分配的双卡掩码。用同一前处理器对照 CUDA 1、2 秩和 CPU 1、2、4 秩的 T08 同步数结果。T1 取 0/2/3，T2 及以上取 0/10/11。失败复验分目录保留两组。已有同一候选、输入和步数的双卡报告时，在 CPU 命令中引用其 `result.json`。保留 T08 四卡验收。
- `--build-for 11` 先查四卡分配，再分别核对两端各自 1/2/3/4 秩的整场逐位一致性。只具备 CPU 条件时可在新目录单独运行 `python3 -B Benchmarks/TGV3D/T11_mpi_bitwise.py "$CPU_TEST/lbm3d_solver_contract" "${BACKEND_RUN:?}/fifo-cpu" --cpu --preprocess "$CPU/lbm3d_preprocess_contract"`，保留 CUDA 待验项。两次端内核对不能抵扣跨端对照。
- `--build-for backend-parity` 另用 `TEST` 目录中的断点比较器。先建立 `BACKEND_RUN` 父目录，保留 `parity` 子目录给脚本创建。见[曲壁跨后端验证](../Tests/Core/BackendProbe.md#曲壁跨后端验证)。`--core-only` 单列这项模块验证。
- T15、T23 等整场对照使用 CPU 和 TEST 的测试入口。T75、T77、T82 等含原生参数的脚本使用 CPU 和 GPU 的测试入口。T70、T71、T72 的构建目录也需含相应的测试入口。测试脚本若混合使用配置与原生夹具，配置分支仍调用同一个配置解析器。
- 通过 `installed_delivery.sh` 检查每个发布命令拒绝位置参数、直接赋值、追加覆盖及缺失文件名，且不生成输出。安装模板测试仅将 `--reference` 指向测试入口，实测对象始终使用安装包。


## 计算后端选测

[CPU 与 CUDA 共用计算探针](../Tests/Core/BackendProbe.md)覆盖 AA 和 Halo 的线性索引解码、单胞碰撞及诊断归约。生产 AA 顺序和通信仍由双缓冲参考、T11、T18 等检查。

按[统一计算后端原则](../Docs/LBM-project-constraints.md#统一计算后端)核对实际调用关系。修改探针或其包含的头文件、后端构建入口时，`--build-for backend-probe` 列出 CPU 和 CUDA 两个探针目标。共享求解行为还须核对同输入跨端结果和改动影响的恢复路径。曲壁 `backend-parity` 保留短程交接，涉及舍入风险、失败或指定补验时追加 `--continuous`。新增共享路径须同步更新选测规则和触发测试。

## 增量构建与选测

按 [BE 审查规则](../Docs/BE-review.md)核对预计与实际执行范围。下列命令用于构建与选测，结果按原测试判据逐项确认。

对同一配置复用已有构建目录，将本轮所需的目标放进一次构建命令。仅改测试脚本且制品和输入未变时复用二进制。生产和带测试钩子版本使用独立目录。[应用内部的编译边界](../Source/CoreExtensions.md#应用内部的编译边界)列出共享范围。

同一构建目录串行执行配置、构建和预演。已配置的 Linux 单配置 Ninja 目录统一走 `python3 Tools/incremental_build.py "$GPU" exaflow`，可加 `-j 4` 或 `--preview`。按需替换目录及目标名。入口使用目录互斥锁，冲突时退出。裸 Ninja、CMake 和 IDE 不遵守此锁，首次配置、手动重配和外部构建也须错开。不要在构建期间执行裸 `ninja -n`，它可能删除编译器刚生成的依赖文件。

FW-H 的 P3 几何检查、R2 故障夹具及 R3 与历史回放共用同一目录锁。R2 先锁父目录，再创建并锁定 `fwh-cpu`，直至配置、HDF5 路径检查与编译结束。锁冲突时等现有构建结束后重试。安装程序没有匹配的 CMake 缓存时仍在临时目录独立编译几何检查。

入口在预演时保留依赖文件。若现存 CMake 对象的 Ninja 记录为有效但零依赖，预演会拒绝，实际构建会删除这些可再生对象，由原构建图按需重编。构建后再发现零依赖则返回失败，禁止使用本次产物。排除并发或编译器依赖输出异常后重新构建。该检查无法识别非空但不完整的记录。其他生成器仅转交实际构建，不提供 Ninja 审计。专项复测用 `python3 -B -m unittest Tests.Reviews.test_incremental_build`。

对单配置 Ninja 构建，入口在锁内按对象记录编译器列出的依赖路径、内容摘要和对象时间戳，保存在构建目录的 `.exaflow-deps-v1.json`。第一次接管已有目录会使未核实的受管对象失效。同步时即使保留原时间戳，所有受影响的消费者也会失效，由 Ninja 按本批目标重编。预演不会修复对象，遇到普通时间戳无法解释的变化时先实建。构建期间停止同步源码，若检出外部输入在构建期间变动，核对后重建。此检查不覆盖未列入依赖的输入、外部库和可执行文件身份，仍须核对候选清单与实际程序。

配置或工具链未变时由生成器判断是否需重配。切换编译器、MPI、AMReX、HDF5 或 CUDA 架构时单独核对配置。仅有静态目标的 HDF5 安装可通过 `HDF5_DIR` 指定上游包目录，保留用户指定的库类型。遇到配置警告须验证实际并行库和读写结果，不能省去依赖探测。

验证设备链接边界时，使用同一组目标对照编译、设备链接、归档和主机链接。配置入口变化应只重编该入口并重链使用它的程序。修改应用采样实现时，生产程序和契约入口共用一次设备链接，T17 独立链接。改上游 CUDA 静态库应使共享设备链接失效。独立验证后复查空构建零动作。按[实测记录](../Tests/Reviews/quality_b5bc54dd.md#e3-共享设备链接与并行-hdf5)区别并行墙钟时间和各项工作量。

### 按需复用配置探测

日常使用已有构建目录直接增量构建。频繁重新配置时，可在独立开发目录使用 [CacheProbes.cmake](../cmake/CacheProbes.cmake)。在原配置命令后追加以下参数，保留原有编译器、MPI、AMReX 和 HDF5 参数。

```sh
-DCMAKE_PROJECT_LBM3D_INCLUDE="$PWD/cmake/CacheProbes.cmake"
```

需有可运行的 ccache，并建议将 `CCACHE_BASEDIR` 设为包含构建目录的工作区绝对路径，指定独立的 `CCACHE_DIR`。工作站可在加载开发环境后执行 `source "$EXAFLOW_DEV/probe-cache-4.5.1/env.sh"`。如已有项目包含脚本，不覆盖其设置。通过 `-UCMAKE_PROJECT_LBM3D_INCLUDE` 撤销本选项。缺少 ccache 时照常配置。

该脚本在主项目初始化编译器之后，为嵌套 C/C++ 配置提供默认启动器，已有启动器优先。缓存编译对象，每次重新执行 MPI 链接与判断。使用 `ccache -s` 核对命中，检查主项目编译命令未变。切换依赖或工具链时另用干净目录核对。发布验证不依赖此选项。

### 按任务合并构建目标

日常先用下面的命令查看计划。脚本只列建议，不运行构建和测试。任务编号沿用计划中的名称。指定 `--build-for` 但不给编号时合并全部已选快速任务。只核对一批任务时，保留其余待验任务和原有参数。JSON 中新增的 `build_batch` 仅在使用该选项时出现。

```sh
python3 -B Tools/plan_regression.py --paths Source/Output/ProbeSeries.cpp --build-for
python3 -B Tools/plan_regression.py --paths Source/Output/ProbeSeries.cpp --build-for 22 --json
```

第一条按 CPU、GPU、TEST 分目录去重。第二条只需要 CPU 的 `lbm3d_preprocess_contract` 和 GPU 的 `lbm3d_solver_contract`。ChannelWMLES 的 preprocess.inputs 或 run.inputs 单独变更时只跑 input 和 restart，后者包含 AA。脚本仍接收第三个路径，只有原生冲量和收支测试需要构建该程序。T82 仅测分段续算时用生产入口，包含断点路径保护时还需传入 `--contract-solver`。T84 的生产程序和带钩子程序位于不同目录。遇到未映射文件、计划外编号、未登记任务、全局 build 审查或定版模式，构建建议返回错误。可去掉选项查看原始计划，另核对专项依赖。

整批建议中，`targets` 给出按配置去重的目标，`external` 列出额外工具，`manual` 和 `remaining` 保留需单独核对的任务。显式指定编号时，未选入本批的项也在 `remaining` 中。显式要求生成未支持的构建入口仍报错。外部工具及人工任务须按原计划完成，不能用自动目标代替。

T34 带入 T33 的输入、包与 STL。T33 同时列出两项可选包契约目标，按[球体说明](../Benchmarks/RefinedSphere3D/README.md)传入。T70 使用 CPU 写入和审计程序。T15、T23 的字段管道使用带钩子入口。T78 和 T80 的 `78write` 共用 T67 夹具，T77 自行以 mpicxx 编译统计库。T79 另用 NumPy、h5py 和 pvpython。故障注入和复合 FW-H 检查仍须单独核对。

只需检查编译时可用 `python3 Tools/incremental_build.py "$GPU" exaflow_diagnostics` 验证采样对象，不链接程序。若已确定要执行多项测试，直接一次构建同目录的全部所需目标，允许独立链接并行。分批仅适用于本次确实只需要部分制品的情况。构建完成不计作测试通过，仍须按原计划核对未验项。

### 夹具与配置检查

- 只改 P3Geometry.cpp 时快速计划仅构建并运行 CPU 目标 `lbm3d_p3_geometry`。和 R0 同时命中时由 P3 合跑覆盖。脚本使用当前源码的本地 CPU 构建目录时由 CMake 跟踪头文件和编译选项。使用外部程序或安装目录时保留临时编译。运行前完成同一构建目录的其他构建任务。
- T83 input 的六个 CPU 拒绝用例最多同时运行两个进程，每个进程独占工作目录并核对自己的错误信息。包写入、跨卡和其他用例仍按原顺序执行。
- 快速计划中，RefinedSphere3D 模板触发 smaginput 的 sponge，TGV3D 触发 models、invalid 和 eb。两组取并集。未知变更伴随该任务、共享脚本变化或发布盘点时保留全部模型输入检查。

### 先复现，再核对完整计划

明确修改行为后用 `--focus` 查看最先可运行的专项。它与 `--build-for` 分开使用。只接受已选、未阻塞的快速任务。JSON 的 `first_pass` 保留原计划，`remaining` 包含全部待核对任务。限于一次复验时按该命令运行。直接执行完整组时，已包含的前置用例只跑一次。

```bash
python3 -B Tools/plan_regression.py --paths Source/Solver/RunControl.cpp --focus restart-time
python3 -B Tools/plan_regression.py --paths Source/Application/Checkpoint.cpp --focus restart
python3 -B Tools/plan_regression.py --paths Source/Output/ProbeSeries.cpp --focus segments
```

运行控制和断点改动在提交前核对原始失败。用有效的 `state_1` 同时检查预检和实际运行。过早目标必须在读档和启动日志前拒绝，相等目标须恢复原步并零步结束。构建入口修改先运行 `Tests.Reviews.test_incremental_build`，在有 CMake、Ninja 和 CUDA 的工作站补齐本机跳过项。历史失败仍通过 `--review` 带入。

用 [统一计时入口](time_regression.py) 包装命令。用同一候选清单摘要标记构建、选测和测试，复验加 `--retry` 并保留原失败行。每行 JSON 记录命令、退出码、墙钟秒、CPU 秒及子进程最大 RSS（KiB，非并行总峰值）。命令行须避开敏感参数。同等覆盖的前后对照与子项用时分开报告。

```bash
python3 -B Tools/time_regression.py --log "$LOG" --candidate "$ID" --stage select --label control -- python3 -B Tools/plan_regression.py --focus control
```

阶段取 `build`、`select` 或 `test`。T10 运行前指定尚不存在的 `T10_RUN` 目录，前置目录另带组名后缀。完整双卡和 MPI 用例还需设置已分配的 `FIRST_GPU`、`SECOND_GPU`。

A5 的 `--build-for smaginput` 必须使用 CPU 的 exaflow_preprocess 和 GPU 的 lbm3d_solver_contract，旧式参数拒绝检查依赖契约入口。默认串行，显式分配设备后可给脚本追加 `--gpus 2` 至 `--gpus 4`。设备列表取父进程允许的 LBM_GPU_MAP 或 CUDA_VISIBLE_DEVICES 前若干项。每卡串行执行分配到的工况，预检与对应实跑绑定同卡，独立目录共用同一模板的只读包。每个检查仍启动独立进程。并发仅用于缩短等待，卡时敏感时保留单卡。

### 按案例合跑

`--build-for` 为 aa、bodies、channel、user、10、75、82、83、smaginput 各生成一条包含本批全部子项的命令，JSON 对应 `build_batch.fixture_commands`。bodies 需要四卡，第三个参数为 CPU 的 `lbm3d_eb_package_contract`，用于重发遗漏单个反射源的具名支撑并核对双秩拒绝。T75、T83 的生成命令携带 `--default-mapping-only`。手动运行见[默认分区下的选测](#默认分区下的选测)。其余任务仍按计划执行。编号重复或多个文件触发同一脚本时只运行这条合并命令一次。保留独立的预检、实跑、失败注入和跨分区比较。默认只在脚本内共享输入。不同候选、不同批次不复用临时包。

完整回归或共享存储驱动、FW-H 归档链路变更时，已选的 P3 R1、R2 和 P5 联合恢复命令直接使用同步 MPIO。核对父档授权前缀、恢复后的新归档和独立修复结果。

FW-H P3 快速计划的具体命令见 JSON 的 `additional_commands.fwh-p3`，原因仍在 `additional`。只改 R1 就单跑 R1。修改 R0 同时触发引用其校验函数的 R1 和历史迁移。变更共享入口或生产代码时保留受影响的整组检查。未知变更伴随 P3 或发布盘点时恢复六条独立命令。

- `fwh-p3@les` 单独调用 `check_p3.py --les-restart`。无壁 16³ TGV 使用 Smagorinsky，Cs 为 0.1。单进程开关 FW-H，按全局块逐字节核对第 3、4 步 AA。第 3 步从单进程恢复至双进程，核对第 4 步 AA 与四步完整面记录。完整 P3 和包含 P3 的联合命令复用 L0 案例包，不重复选跑。
- `fwh-p4@native` 的快速命令见 `additional_commands.fwh-p4`。`check_p4.py --native-only` 只跑固定单体两步动态工况，共用案例包、双进程布局和断点控制，追加一次关闭 FW-H 的求解。按唯一面元顶点集合精确比较原生密度，关闭时不得产生 FW-H 输出。与完整 P4 同时命中时只运行完整组，保留静止、粗细对比与组合体恢复检查。
- 修改 `StepObserver.H` 时同时选中这两项。可用 `--build-for fwh-p3 fwh-p4` 生成两个生产入口及对应运行命令，按 `build_batch.fixture_commands` 各执行一次，另行核对 `remaining`。只有单独命中上述快速子项时支持此构建方式。复合命令或完整组仍须核对专用夹具与外部工具。
- RefinedSphere3D 的输入与几何触发 P3 整箱检查，已包含几何和 LES 续算。联合 R0 覆盖整箱时只执行联合命令。Assembly 的输入和 STL 触发 P4 多体、混合及 P5 交付检查，按预处理输入与几何的实际读取范围补 R0、R2、R3。FixedSTL 的静止壁面还需 P4–P6 联验。具体命令以 `additional_commands` 为准，完整组、未结失败和人工补测优先。
- 模块边界检查覆盖 Sampling 与 Output 直接调用 AA 推进。生产 C/C++ 代码通过 AMReX 协调进程，原生 HDF5 头、类型、常量和函数只允许出现在 [CaseIO 私有后端清单](check_module_boundaries.py) 内。离线断点校验器保留独立读端。静态检查不展开宏，间接调用及状态不变性仍由代码审查和运行对照验证。

快速计划同时命中 R0 和 R1 时用 `check_p3_r1.py --with-p3-r0`，两者通过同一只读 L0 包依次完成断点和离线修复检查。仅需 P3 与 R0 时仍可用 `check_p3_r0.py --with-p3`。P3 先完成全部断言，R0 在同一进程内按前处理路径与完整输入匹配 L0 案例包，再按求解程序路径、MPI 进程数及完整控制文本匹配关闭采集和隔步采集两组结果。运行期间须固定制品和环境。包只读。密封断点记录绝对路径，P3 结束后将对应临时输出原地独占移交 R0，故障注入后禁止复用。未匹配项重新执行，不保存跨批缓存。

```sh
python3 -B Tools/plan_regression.py --paths Source/Solver/SingleLevelDriver.cpp Source/Output/ProbeSeries.cpp --build-for 82
```

该组合同时选中 control 和 segments，使用一份固定 STL 案例包。命令默认保留各脚本的原始进程数。仅分配两卡时，user 与 T82 可显式追加 `--two-gpu`，分别记录受限覆盖。T83 的入口流与清单专项保留四进程检查。单进程不经 mpirun，GPU 子进程仅见分配列表的首卡，多进程仍由 rank_gpu.py 按本地进程号绑定。

### 运行包候选

仅在跨机复用交付制品或打包时使用以下入口。先按项目约束校验同步清单，保持依赖安装只读，三个新目录和输出目录均放在源码树外。下例沿用工作站的 AMReX 与 HDF5 配置目录，按实际资源给定并发数和架构。

```bash
common=(-DCMAKE_BUILD_TYPE=Release -DHDF5_DIR="$HDF5_DIR" -DLBM_DISTRIBUTION_FP32=ON)
cuda=(-DAMReX_DIR="$GPU_AMREX" -DCMAKE_CUDA_ARCHITECTURES=70 -DLBM_PREPROCESS_ONLY=OFF)
python3 -B Tools/runtime_candidate.py build -j 8 "$CPU" "${common[@]}" -DAMReX_DIR="$CPU_AMREX" -DLBM_PREPROCESS_ONLY=ON -DLBM_BUILD_BENCHMARK_CASES=ON
python3 -B Tools/runtime_candidate.py build -j 8 "$GPU" "${common[@]}" "${cuda[@]}" -DLBM_ENABLE_TEST_HOOKS=OFF
python3 -B Tools/runtime_candidate.py build -j 8 "$TEST" "${common[@]}" "${cuda[@]}" -DLBM_ENABLE_TEST_HOOKS=ON
python3 -B Tools/runtime_candidate.py check "$CPU" "$GPU" "$TEST"
bash Tools/package_runtime.sh "$CPU" "$GPU" "$TEST" "$OUTPUT"
```

每个 Ninja 目录保存 `runtime-candidate.json`，按相对路径和内容比对源码，按各自的真实路径复核配置、工具、编译器报告的依赖、绝对路径链接输入与安装目标。原源码目录须可读。源码树仅排除 Git、Python 和格式工具缓存，额外文件也会影响身份。打包会再次持锁核对三份记录，安装包内的 `candidate.txt` 留存摘要，原记录随构建证据保存。缺少记录或核对失败时重建受影响的候选，禁止给既有二进制补录。普通开发、SDK 和手工 CMake 操作仍按原流程验证。相同编译配置下可用 `build --with-r2` 合并[FW-H R2 夹具](../Tests/FWH/README.md#p3-固定盒真实流场接入)，复用时显式传入 `--reuse-cpu`。

## 生成测试计划

在仓库根目录使用 Python 3.10 及以上版本。以下命令只读文件和 Git 状态，不编译、不连接工作站、不启动算例。

```sh
# 查看当前工作树相对 HEAD 的改动
python3 -B Tools/plan_regression.py --explain

# 核心基础分支专项，关闭动网格、湍流模型与壁面函数
python3 -B Tools/plan_regression.py --core-only --explain

# 已提交的分支改动需指定比较起点
python3 -B Tools/plan_regression.py --base "$BASE" --json

# 对比上次归档的完整候选，适合多轮修复
python3 -B Tools/plan_regression.py --manifest "$PREVIOUS/candidate.sha256" --explain

# 估算单一功能的影响范围
python3 -B Tools/plan_regression.py --paths Source/Output/ProbeSeries.cpp

# 仅列出整项目定版的核对清单
python3 -B Tools/plan_regression.py --release
```

- 默认比较提交与当前工作树，包含暂存、未暂存、新增和删除。重命名按原路径和新路径分别核对。清单模式逐文件比较 SHA-256，格式为哈希、两个空格和仓库相对路径。清单应放在仓库外或忽略目录中。
- 工作站同步清单只证明所列文件的传输范围。`--manifest` 复测使用上次完整已验候选的清单。已登记的[团队配置](../Docs/agent-team.md#配置与加载)归入本地检查，核对 TOML、角色权限和交接约定。新增未知配置仍需人工核对。
- `--paths` 仅模拟所列路径。实际审查须核对完整变更。JSON 中 `jobs` 为选中的调度任务，`additional` 列独立专项和人工核查，`local_only` 为只触发本地检查的文件。每项说明触发文件或前置依赖。
- `local:` 标识无需启动生产作业的检查，仍在授权工作站执行。修改 Tests 下的 IBM、Preprocess 和 Reviews 单测时，按模块列出相应的 unittest 命令。脚本和配套单测同时变更时合并同一命令，缺失的单测须核对替代覆盖。
- 容量、TGV 冒烟及旋转球单文件单测缺失时列为待验证。执行时须核对测试数与断言，发现零项不得记为通过。
- 遇到未登记文件列入 `unmapped` 并以状态码 2 退出。先核对调用关系、编译选项、默认参数、读写端及失败路径，再补充规则。新增源码同步更新[映射](plan_regression.py)与[单元测试](../Tests/Reviews/test_plan_regression.py)。同一文件内的行为差异由负责人复核。
- 纯说明按差异逐项核实。保留原始 `--explain`，记录基线、文件、改动范围和判断理由。例如仅修正 `Docs/fwh-task.md` 的错字，核实命令、参数、判据、引用和交付内容均未变后，可记录九组建议止于 T0。文字与实质修改混在同一文件时保留全组。跨文件混改按其余触发原因取并集，保留前置任务和未知路径。无法区分时按原计划执行。
- `Docs/fwh-acceptance.csv` 属于验收契约，`Docs/FWH-install.md` 进入交付包，需要保留对应检查。不得按扩展名批量排除。
- [历史阶段台账](../Docs/Archive/DevelopmentPlans/phase-acceptance.csv)与其迁移前路径共用一次只读检查，核对归档摘要、证据和待验证记录。球体协议与 TGV 参考输入按现有摘要复核。FW-H 交付清单及其成员变更合并为一次清单核对，同时保留独立功能和交付检查。详见[资产检查](../Tests/Reviews/test_regression_assets.py)。检查失败须复核证据，禁止自动刷新摘要。
- 计划没有执行结果。先跑相关单元测试、风格和模块检查。只改文字或格式时，无需运行 GPU 案例。改了公共头、构建或安装接口时，按影响另验安装消费者和交付包。影响推进开销时加 T16。各案例按所选模式保留必要的 rank、步数、负例及判据，详见[提交前审查](../AGENTS.md#提交前代码审查)。

### 智能选测与交接

单项开发或整批候选就绪后先运行 `python3 -B Tools/plan_regression.py --explain`。按 [BE 规则](../Docs/BE-review.md)复核实际影响。工具只生成计划，不执行测试、不自动查找历史日志。原有 `jobs`、`additional`、子项和构建建议保留。新增 `selection` 给出本轮判断，`--json` 列出逐项依据。

| 字段 | 如何使用 |
|---|---|
| `required` 必测 | 先做 `local:` 本地检查，再按前置关系执行选中的任务与专项。同一项合并所有触发原因 |
| `reuse` 复用 | 仅列入已核定且通过下述核对的历史证据。重验前置或出现新影响时重新选测 |
| `omitted` 省略 | 区分未命中、同组已覆盖和快速模式延后。仅限本轮。存在未知路径时不推断其余任务无关 |
| `pending` 待验证 | 未映射路径、资源或证据缺口及受阻的下游。核心专项排除的模块另验。保留原始任务和原因，受阻项留在构建批次的剩余清单，不生成该项执行命令，不能计入通过 |

主选测器与 WMLES 补充入口遇到未映射变更、范围内待验证、交错复测或拆查时均返回 2。核心专项排除的模型任务仅提示另验。解除阻断后按完整差异重新生成计划。

模块负责人交接行为变化、遗漏风险和上次失败，架构师将需要补充的判断写入仓库外的 JSON。无补充项无需建文件。日常快速回归用 `--review` 传入，不能与 `--release` 或 `--core-only` 合用。记录随本轮证据留存，未结项下轮继续带入。以下示例可直接用于模拟。

```json
{
  "failed": {"long": "上轮长窗出现漂移，按原条件复验"},
  "require": {"fwh-p5": "联合采样使用了变更后的共享掩码"},
  "pending": {"78write": "双卡尚未分配，由高性能计算专家在资源可用后核对输出"}
}
```

```sh
python3 -B Tools/plan_regression.py --paths AGENTS.md --review "$REVIEW" --explain
python3 -B Tools/plan_regression.py --review "$REVIEW" --json
```

键用完整任务编号，值写明依据。未结失败和补测即使不在文件差异中也会加入，补齐前置并取消该项的子集与短窗限制。保留原失败条件，必要时补充矩阵外的复现命令。待验证项也保留在任务清单中，资源恢复后移入 `require` 或保留在 `failed`，重新核对。显式待验证或未映射时输出计划并退出 2。无效记录、未登记编号或重复键报错。退出 0 只表示生成了计划。

复用时使用 `--manifest "$PREVIOUS/candidate.sha256" --review "$REVIEW"`。由架构师先核实上次完整已验候选、实际通过范围、制品、配置、输入、分区、脚本、判据和环境的等价性。记录中加入以下字段，替换占位符。日志路径相对记录所在目录。摘要均为文件原始内容的 SHA-256 小写十六进制值。

```json
{
  "manifest_sha256": "<已验清单本身的摘要>",
  "reuse": {
    "14": {
      "log": "logs/T14.log",
      "sha256": "<通过日志的摘要>",
      "basis": "已核对制品、完整收敛窗口、输入、环境和判据，候选只改说明"
    }
  }
}
```

清单不匹配时报错。日志缺失、为空或摘要变化时自动补测。复用不能移除已触发任务、前置或未结失败。摘要只验证文件身份，工具不判读日志中的通过条件。记录不接受直接跳过任务的指令。测试选择器本身的改动用 `python3 -B -m unittest Tests.Reviews.test_plan_regression` 验证。

### 批量验证与异常拆查

按 [BE 规则](../Docs/BE-review.md#批量验证与异常拆查)组批。只有需要保留分项关系或安排拆查时才需在 `--review` 记录中加 `batch`。下面模拟三项整改共享同一文件，第一项另有独立检查。

```json
{
  "batch": {
    "items": {
      "fields": ["Source/Output/SamplePlane.cpp", "Source/Output/VolumeOutput.cpp"],
      "rounds": ["Source/Output/VolumeOutput.cpp"],
      "mask": ["Source/Output/VolumeOutput.cpp"]
    },
    "independent": {"fields": {"17": "单独核对终态采样"}}
  }
}
```

```sh
# 模拟上述记录
python3 -B Tools/plan_regression.py --paths Source/Output/SamplePlane.cpp Source/Output/VolumeOutput.cpp --review "$REVIEW" --build-for --explain
# 实际组批以批前提交和整个当前候选为准
python3 -B Tools/plan_regression.py --base "$BATCH_BASE" --review "$REVIEW" --build-for --json
```

- `items` 按记录顺序列可独立还原的单元，强依赖项合列。路径并集必须与完整差异一致。分项编号关联外部补丁、依赖及自查记录，工具只核对路径，不能识别同文件内的补丁边界。交互风险用顶层 `require` 补齐。
- `batch.independent` 按分项列出须独立验证的任务和理由。另在对应候选执行并留证。整批仍保留这些任务，构建目标按配置合并。独立验证用的候选与整批候选相同时按等价证据去重。
- 正确性失败用顶层 `failed`。性能或内存异常先在 `batch` 内加 `"recheck": {"74": "推进耗时异常，交错复测"}`。架构师核对实测后，确认退化则将该任务转入 `confirmed`，沿用任务编号与依据格式。未复现时留存两次证据并说明处置，未决项继续带入。工具不自动判断测量结果。AMReX 复用专项的 3% 只适用于整包前处理相对专项起点的累计耗时增幅。
- `batch.isolate` 汇总失败与确认退化的任务。`split` 仅提供候选分组，不授权执行二分。正确性失败按原场景直接定位。只有交错复测确认整体明显退化且总体架构师决定二分时，才用隔离候选按相同输入复验两组，继续缩小异常组或检查组合影响。拆查只跑复现场景及必要前置，修复或撤回后更新分项，按原基线重新生成完整计划。
- 分项独立检查、复测与拆查任务强制选入，保留前置和完整窗口。另附实际失败参数及复现命令。启用 `batch` 后，若仍有待复测或拆查的任务，工具输出计划并退出 2。计划不会改写源码、运行验证、批准提交或触发独立稳定化审查。

### 卡号与测试资源

使用 Open MPI 和 `rank_gpu.py` 时，同一节点各进程应继承相同的可见设备列表。T08、T15、T17、T22、T34、T67、T75、T82、T84 和 user_config 双卡快检用 `--two-gpu`。例如已分配 `CUDA_VISIBLE_DEVICES=0,2` 时，省略 `LBM_GPU_MAP` 或按相同设备标识指定顺序，如 `2,0`。本机活跃进程所用的前缀必须完整、互异且落在分配范围内。调度器逐进程独立绑卡时应沿用调度器绑定，避免再次分卡。

T08、T11 和 T18 按设备列表顺序选卡，不假设 NUMA 节点数或卡槽拓扑。T08 和 T18 的额外启动器选项通过 `--mpi-options` 显式提供。T18 保留 1～4 进程完整矩阵，必须分配四卡。T10 默认取首个可用设备，显式的 `--gpu`、`--second-gpu` 必须位于已分配设备内。

### 采样和启动器快速检查

- 修改固壁归档行序或缓冲管理，先设 `CPU_AMREX` 为 CPU 安装前缀（含 `include` 和 `lib`），执行 `bash Tests/FWH/p5/supports.sh`。脚本只编译一次，分别在单进程和双进程检查跨进程采样、空所有者、四帧压力和速度、驻留与非驻留质心表切换及工作区复用。合入前另验实际 GPU 采样、归档和续算。
- `capacity-unit` 用 `python3 -B -m unittest discover -s Benchmarks/TGV3D -p T02_capacity_unit.py` 在 CPU 上检查容量输入生成、扫描计划、日志和拒绝路径。单改 T02、T03 或其专用输入无需启动 T11。单卡可计算上限仍需专项实测。T11 使用的 128³ DNS 输入继续触发整场检查。
- `tgv-unit` 用 `python3 -B -m unittest discover -s Benchmarks/TGV3D -p T08_gpu_smoke_unit.py`，在 CPU 上检查启动器、失败清理、时间点、摘要和 T11／T13 共用的单帧 FIFO 读取。T13 的四帧共用 120 秒期限，按帧长读取并分别记录首个差异。T11 默认保留供逐字节比较的参考场。仅消费摘要时可用 `capture_reference=False`，返回的场为 `None`。传入参考场时仍检查完整长度和首个不一致字节。

### 固定 STL 快速检查

`stl-contract` 使用 CPU 构建目录 `$CPU`。先验证记录分段、闭合曲面、相交和文件分片。各进程共享同一临时目录，分片测试自行清理文件。

```bash
(
  set -e
  work=$(mktemp -d)
  python3 Tools/incremental_build.py "$CPU" -j 3 lbm3d_{distributed_records,distributed_surface_validation,stl_shard,surface_intersection}_contract
  "$CPU/lbm3d_surface_intersection_contract"
  export OMP_NUM_THREADS=1
  for n in 1 2 4; do
    mpirun --bind-to none -np "$n" "$CPU/lbm3d_distributed_records_contract"
    mpirun --bind-to none -np "$n" "$CPU/lbm3d_distributed_surface_validation_contract"
    mpirun --bind-to none -np "$n" "$CPU/lbm3d_stl_shard_contract" "$work/body.stl"
  done
  rmdir "$work"
)
```

涉及 EB2 输运或写包时再按计划运行 [T69](../Tests/Preprocess/T69_eb_transport.py) 和 [T70](../Tests/Preprocess/T70_eb_package.py)。T70 完成每个案例的几何、读回和指定负例后删除该临时包，跨分区比较保留相对路径与逐块摘要。

### WMLES 补充选测

通用计划将模型专项的触发文件列在 `additional.wmles` 中。核心专项使用 `--core-only`，共享源码触发的核心测试仍保留。模型专项向两个脚本传入相同的文件列表。下例覆盖平壁统计和无壁 LES 衰减。

```sh
set -- Source/LBM3D/WallLaw.H Benchmarks/ChannelWMLES/statistics_window.py Benchmarks/TGV3D/smagorinsky_decay.py
python3 Tools/plan_regression.py --paths "$@" --json > plan.json
python3 Tools/wmles_regression.py --paths "$@" --plan plan.json
```

共享的通道程序在生成构建目标前参与选测。只改通道示例输入时仍可选跑输入与续算。若同时修改原生通道程序，须覆盖冲量和收支。展开后的专项任务同步列入选测结论和构建计划的剩余任务，显式指定的构建范围保持不变。未结失败、补测和待验证原因仍需按原记录核实。

## 按测试目标执行

安装后的模板和验证程序分开选测。`install` 运行 `Tests/Core/installed_delivery.sh`，检查模板在解包环境中的运行和复用。`verify` 从解包目录执行 `python3 verification/bin/exaflow_verify.py 新目录`，按 `arguments.verify` 追加 `--case tgv`、`--case duct` 或 `--case sphere`。涉及多个验证案例或验证入口自身变化时，缺省 `standard` 同时检查 TGV、方管和小球。小球的六次恢复预检读取元数据，不能取代 T75 和 T82 的实际续算。

曲壁生产驱动和试验输入仍触发相应运行。单改读回、统计或绘图脚本时，用既有结果副本回放受影响的步骤和下游。缺少所需原始数据时标为待验证。定版清单包含曲壁 WMLES、布局上限和集合回调检查。曲壁长程研究单列，核心专项保留共享的实体边界检查。

只改 ChannelWMLES 的 Statistics.html 时，离线检查安装路径、页面链接、日志合并与导出。基础输入保留通道输入和续算检查。W22 与统计续算输入按完整安装回放选测，H35 和反号初态再核对安装别名。

完整隔离安装检查包含 ChannelWMLES/W22 三份初态的独立四步回放，以及 H32 扰动初态从第 200 步恢复至第 400 步的统计记录检查。短模式和核心模式跳过上述检查。Re5200 长时统计链按原物理签收范围单列。定版盘点同时列出显式网格独立读回 `mesh-contract`、生产科学场开关对照 `field-replay` 和配对 I/O 诊断 `field-io`。诊断构建的耗时不用于推进效率对照。

断点比较器的故障测试 `verify-state` 由开发环境单独执行 `PATH="解包目录/bin:$PATH" python3 Tests/Core/verify_state_contract.py 解包目录/verification/bin/lbm3d_compare_state`，使用同一安装包内的 `exaflow_fwh_pack`，需要 h5py，无需 GPU。只改这份测试脚本时无需重跑模板。修改打包入口或安装构建规则时，同时检查模板、随包验证程序和比较器。

T22 在同一次单进程推进中对照逐步与隔步数据，另保留多进程独立历史、仅细层、跨批及失败用例。T82 的 `--only segments` 覆盖切格参考、写入失败后的有效前缀、空组和跨分区续算。`--only restart-paths` 单选时使用有效探针生成真实断点，省去切格参考与独立体场。与 `probes` 或 `segments` 合用时保留这些对照。原有 `--only restart` 仍覆盖两者。若同时改动探针和断点、路径或暂存文件处理，采用较完整的选择，保留预检和真实运行两类负例。

修改工作目录保护时，T82 必须包含 `--only restart` 或执行完整脚本。测试覆盖迁移层目录、子目录、可按名读取但不可列举的断点根和独立工作目录。只运行 `--only paths` 不覆盖迁移断点。

初始化和单步入口改动选 T10，双卡用 `--second-gpu 1` 覆盖奇偶相位冲突及空 rank 的同相位步号冲突。步数上限用恢复回调构造最后一个合法步，无需长程推进。

单层驱动使用 `SingleLevelDriver.H`。变更此头时，外部安装测试和运行控制测试同时执行。对照旧提交时，删除 `Driver.H` 仍会触发外部消费测试。`Tests/PackageConsumer` 检查安装目录中没有旧头文件，主程序、观察者和海绵算例均使用单层接口。

选中 `correction` 时使用 16³ 周期网格，比较无修正和空操作修正的分布函数，覆盖 AA 两个起始相位与缓冲层。以下命令在源码根目录执行，`GPU` 指向 CUDA 构建目录。

```sh
python3 Tools/incremental_build.py "$GPU" lbm3d_step_correction_contract
LBM_GPU_MAP=0 mpirun --bind-to none -np 1 python3 Benchmarks/TGV3D/rank_gpu.py \
  "$GPU/lbm3d_step_correction_contract" Tests/Core/inputs_contract_16
```

修改 `CoarseFineInterface` 或 `CoarseFineExchange` 时，按层间传递依赖选择 T27～T31 和界面专项。T28 的 `--structural-only` 与 `--thin-only` 互斥。完整 T28 包含结构检查，极薄补丁单独运行。T29 使用同一候选完整 T28 的时间序列。运行 T28 的结构或极薄补丁检查都需要构建 `lbm3d_refinement_hierarchy_contract`。已核验的退役路径只在文件确实缺失时走退役检查。其他删除仍按原依赖选测，未登记路径须人工核对。

修改前处理注册表后，先运行 `python3 -B -m unittest Tests.Reviews.test_user_input Tests.Reviews.test_plan_regression`，再核对默认和 `LBM_BUILD_BENCHMARK_CASES=OFF` 两种构建。精简版使用均匀流与固定 STL 输入做预检和写包，同时确认未编入的案例在预检时报出构建选项。只改某个案例的输入头文件时，按计划执行该案例涉及的安装模板和关联目标。

涉及 FW-H 断点修复时，先将同一候选的 `exaflow_fwh_pack` 所在目录置于 PATH 前端，用 `command -v exaflow_fwh_pack` 核对来源。仅指定前处理和求解器路径不会改变修复工具的查找目录。

运行 T71 需提前构建 CPU 端的 `lbm3d_preprocess_contract`、`lbm3d_eb_package_contract` 和 CUDA 验证端的 `lbm3d_solver_contract`、`lbm3d_refined_surfel_contract`。CPU 检查程序会在 GPU 推进前读取生成的非凸案例包。`T71-les` 单列正系数反射测试，使用同一份验证构建，核心专项排除该变体。

Linux 下，构建 `lbm3d_eb_package_contract` 会同时构建 [归档契约](../Tests/Preprocess/archive_contract.cpp)。T70 用三个 CPU 进程验证 64 位异或、空进程、变长记录偏移、跨分区回读，单秩读块、非根进程 MPIO 配置失败后的一致拒绝和恢复。复核访问属性、用户块和存储标记失败后未发布归档。另在空进程上模拟数据集关闭失败并保留活动对象，要求及时退出且不发布失败归档的 `Identity`。配置、标记和关闭拦截仅链接到测试程序。模块边界检查按源文件核对前处理直接 MPI 调用及共享归档中保留的调用点，不展开宏。共享归档的读写分支和后端范围仍需按实际构建复核。

生产前处理、T69、T70 和独立归档契约均由启用 `AMReX_MPI_THREAD_MULTIPLE` 的 CPU AMReX 管理 MPI 生命周期。变更入口时检查旧 CPU 依赖在配置阶段被拒绝，并核对新依赖下的启动线程级别和历史案例包。修改 [EbTestRuntime.H](../Tests/Preprocess/EbTestRuntime.H) 后须重建两个程序。检查启动器返回码、计算结果和退出标记。单个进程的完成标记不能覆盖启动器失败。若只修改审计程序，T72 可在逐项确认输入、写包程序与静态包校验和后，单独复测 1／2／4 进程写包对应的 4／1／2 进程读取，保留新旧两套日志。

任一 CPU 或 CUDA 公开头文件变更会自动选择 `consumer`，同时保留功能回归。安装清单由[模块检查](check_module_boundaries.py)和选测工具共享。新增公开头若没有功能映射，仍会列入 `unmapped`。只改私有实现不因同名头已安装而追加 `consumer`。

用 `--build-for aa` 生成 GPU 构建目标和单进程命令，限定一张已分配的 GPU。核心分支的 `aa` 任务按 `arguments.aa` 执行 `lbm3d_aa_double_buffer_contract test.core_only=1`。单 rank 保留 1,000 步规范双缓冲对照、两类初值的受力动量及有力和无力的奇偶采样。该开关仅供测试程序使用。缺省模式仍包含 Smagorinsky 附加测试。

纯路径冲突等短程负例优先使用用户配置入口。若必须直接传 AMReX 参数，可在命令行指定 `amrex.the_arena_init_size=0`，以免测试仅为检查文件名就预留大量显存。用户配置预检已经按需分配。容量、显存预算和明确验证预留行为的测试沿用各自设置。

核心基础分支使用 `--core-only`。本分支的网格固定，求解默认采用 `turbulence.model=laminar` 和 `wall.model=resolved`。保留静止无滑移和滑移边界。计划的 `excluded` 列出本次排除的模块检查，交由对应开发任务验证。执行时按 `arguments` 给 T75 和 `installed_delivery.sh BUNDLE` 追加 `--core-only`，并用 `installed_cases.py` 的 `--only` 清单排除 ChannelWMLES。不要传入启用湍流、壁面函数或动网格的可选参数。新模板、外部输入和构建须另核实实际模型与网格。核心专项不能登记为完整定版。

先写清楚本次要检出哪一种错误，选择能触发它的最小输入。只做配置拒绝时用预检。检查读写、推进或恢复时，保留真实写包、跨 rank、奇偶步和异常退出。对同一脚本的多个目标合并调用一次，避免重复写包。选中长程稳定性、容量或性能时仍用约定窗口和规模，缩短后的试跑不能作为该项的完成证据。

计划中的 `arguments` 是附加给对应脚本的参数。多个 `--only` 取并集，重复项只执行一次。有任一路径需要完整脚本时，计划会撤销该脚本的筛选。以下入口不传 `--only` 时保留原完整模式。选跑结果必须写明目标，不能登记为整套通过。

| 入口 | 可选目标 | 保留的检查 |
| --- | --- | --- |
| [用户配置](../Tests/Core/user_config.py) | `input`、`boundary`、`control`、`probes`、`probe-fault`、`fields`、`continuation`、`restart-time`、`restart`、`walls` | 共用基础包。`restart` 包含停时边界 `restart-time` 与探针续写 `continuation` |
| [T10](../Tests/Core/T10_lifecycle_contract.py) | `control`、`init`、`callback`、`mpi` | 运行控制、初始化、回调、双卡冲突。局部通过记为 `selected_passed` |
| [T17](../Tests/Core/T17_final_state.py) | `state`、`probes`、`plane` | 末态有效性、跨卡点采样与批次边界、截面及非法输入分别验证 |
| [T19](../Tests/Core/T19_mixed_boundary_package.py) | `inlet`、`far-field`、`reflection`、`thin` | 每种交线组合保留 0／1／2／10 步 × 1／2／4 rank，薄域保留退化输入拒绝 |
| [T23](../Tests/Core/T23_face_boundaries.py) | `input`、`inlet`、`far-field`、`reflection` | `input` 只预检，覆盖六面法向符号、继承和静止值。流场模式保留 1／2／10 步 × 1／2／4 rank |
| [T75](../Tests/Core/T75_checkpoint.py) | `single`、`refined` | 用可重复的 `--section restart`、`--section integrity`、`--section model` 分别选择逐位续算、完整性和模型身份。每种网格仅建一份包。默认完整性检查包含拒绝退役驱动配置且无断点输出。驱动变更覆盖两类网格 |
| [T82](../Tests/Core/T82_probe_checkpoint.py) | `control`、`paths`、`probes`、`segments`、`restart-paths`、`restart` | 控制、输出路径冲突、切格及固体探针、分段恢复。分段恢复包含连续采样对照 |
| [T83](../Tests/Core/T83_package_contract.py) | `single`、`manifest`、`control`、`input`、`inlet` | 单层旧包拒绝、分层清单、时钟、入口预检和斜入口跨卡探针。`single` 和 `manifest` 用无写端 FIFO 检查元数据拒绝，旧版求解器可能阻塞至超时。各分层目标共用一个包 |
| [T84](../Tests/Core/T84_step_observer.py) | 附项，整项执行 | [只读观察接口](../Source/CoreExtensions.md)的单层、两层、零步、预检、禁用、逐步采样和续算。使用同一候选的前处理、生产版和验证版 |
| [安装模板](../Tests/Core/installed_cases.py) | 对应模板目录名，具体见 `--help` | 仅运行指定模板。选 `FixedSTL` 同时检查外部输入和内置对照 |

例如仅复核斜入口设置和分层奇偶步行为时，在原有程序参数后追加筛选条件。

```sh
python3 Tests/Core/T83_package_contract.py "$PREPROCESS" "$SOLVER" --default-mapping-only --only input --only inlet
```

模板变更还会选中直接读取该输入的测试。`RefinedSphere3D` 的前处理输入、运行输入或 STL 变更都会选中安装模板与 `verify --case sphere`。前处理输入或 STL 变化还会重建分层包并核查相关输出和恢复。新增模板需登记读取者。共用脚本的选测覆盖已知调用路径，改动返回值、命令行或文件结构时仍需检查其他读取者。

### 选择示例

历史联合验证有 88 个调度任务，包含同一测试的写包、运行、汇总、不同模式和进程数组合。工具按 13 组展示，沿用日志中的任务名。数字 `22` 对应 T22。T16、T76、T77 等另列，不能用任务数估算总耗时。

| 变化 | 优先验证 | 何时扩大 |
| --- | --- | --- |
| 探针写出 `ProbeSeries.cpp` | T17、T22、T82 segments、T84、用户配置和写入故障 | 共用临时文件发布逻辑还涉及截面、XDMF 与科学场，补 T14、T78～T80 和 ParaView 实读 |
| 诊断声明 `DiagnosticOptions` 或文件检查 `FilePlan` | 用户配置输入、探针、故障、科学场与续算，T17 截面和探针，T22、T82 路径和恢复、T84、探针写入故障 | 字段与暂存文件命名共用声明，核对 T67、T78～T80、写包和 ParaView 实读。涉及断点规划或应用入口时合并对应任务 |
| 布局文件保护 | `FilePlan`、`StagedTextFile` 改动均补 `regions`，核对暂存名冲突、同名竞争及重放 | 修改加密布局本身时再按 AMReX 分层和几何路径扩展。续算目录保护由 T82 的 `restart` 目标覆盖 |
| 模型选项 `ModelOptions` | 用户输入、T17 的 `state`、T75、T82 的 `restart`、T83 和安装模板 | T17 在主机检查默认值、非法组合及断点标识。核心专项关闭模型，模型分支另测 Smagorinsky、通道和壁面续算 |
| 运行控制 | T08、T10、T17、探针及续算 | 影响分层时钟时补各层子步、极薄补丁与稀疏交界 |
| Halo 交换 | T08、T11、T18、T21、T31、T74、T81 和分区、扩展专项 | 碰撞或奇偶槽映射变化须补 AA 双缓冲参考 |
| 入口、出口和镜面交线 | T19、T21、T24、小球 T61 及相关响应 | 改动缓冲再加 T62、T65 和力项、稀疏存储检查 |
| EB2 反射与反射目标 | T33／T34、T71、T73 和相关小球、路由 | 几何生成与大包回读检查 T72，分区和通信检查 T76 |
| 断点后端 | T75、T77、T82 和故障传播 | 涉及壁面模型状态时补模型续算，涉及共享 HDF5 路径时补对应读写端 |

**分块归档。** `ArchiveDriver`、`BlockArchive`、`Hdf5Archive` 和 `Mpio` 同时影响宏观初态和稀疏强度场，需配对执行 T15 和 T62，并按选测结果检查断点和科学场。用 `--build-for 15 62` 核对构建入口。两项逐位检查需要字段管道，使用 CPU 的 `lbm3d_preprocess_contract` 和开启测试钩子的 TEST 目录下的 `lbm3d_solver_contract`。

**驱动专项。** 省略驱动、显式 `auto` 或 `mpio` 均应通过同步 MPIO 为每个逻辑归档写一个 HDF5 文件。T75 的 `integrity` 检查退役驱动被拒绝且不产生输出。T77 使用 MPIO 对照相同算例和分区下的读写耗时、峰值 RSS 与文件数，跨分区恢复后核对逻辑块摘要。

**T78 与 T80 联测。** 对同一 T67 包和求解器，运行 `python3 Tests/Core/T80_scientific_series.py <求解器> <T67包> <T80目录> --with-t78 <T78目录>`，双卡追加 `--two-gpu`。两个目录均须新建。联测复用本次生成的单秩 0～2 步快照，另跑其余秩数的 T78 体场，仍须分别执行回读。双卡序列回读同样追加 `--two-gpu`。体场回读前用 `cat <T78目录>/s*-r*/config.log > volume.log` 汇集质量记录，再运行 `pvpython Tests/Core/read_volume_paraview.py <T78目录> volume.log --package <T67包>`。自定义黏度、截面、步数或无体场的 T78 继续单独运行。

**科学场专项。** 前缀或诊断声明调整后，运行 `python3 Tests/Core/installed_fields.py <安装目录>`。使用关闭测试钩子的安装程序，检查四种输出预检、错误输入、开关前后逐块 AA 状态、探针与载荷。截面脚本和独立网格预览需要 NumPy 与 h5py。T78 启动前须提供已分配的 `CUDA_VISIBLE_DEVICES` 或 `LBM_GPU_MAP`，设备数须覆盖最大本地进程数。T78 和 T80 直接使用已关闭的 MPIO 输出目录及原 T67 包。T78 在 T67 夹具上用 `pvpython Tests/Core/read_xdmf_paraview.py <输出目录> <T67包> --t67-reference` 核对固定摘要，其他几何省略最后一个参数。T80 用 `pvpython Tests/Core/read_series_paraview.py <输出目录> <T67包>` 核对时间序列和质心。常规回归归档摘要和日志后清理临时场、案例包与重复构建。

**显式网格与并行写入。** 修改 `MeshFile`、`MeshLayout` 或共用写入器时，另外执行以下检查。两个专项目标均需显式构建，不安装。

1. CPU 构建 `lbm3d_mesh_field_contract`，空目录中用 `mpirun -np 4` 启动，再用 `python3 Tests/Core/check_mesh_field.py <目录>/trial.xdmf` 验证三进程空选区、静态节点量与逐帧面元量。
2. 使用同一 FixedSTL 案例包和关闭测试钩子的两个程序，运行 `python3 Tests/Core/field_io_benchmark.py <基线> <候选> <包> <新目录> --ranks 4 --case mesh`。另换新目录测 `--case all` 和 `--case volume`。按分配限制指定进程数，例如两卡用 `--ranks 2`，保持相同设备映射。交错三轮，保留设备与负载记录，逐轮核对值和结构摘要。追加 `--sync` 时，每轮在求解器退出后、回读前单独计时同步本次输出的 HDF5、XDMF 文件及目录。分开报告最慢进程帧时间、进程墙钟、剩余同步和含同步总时间。默认 30 步。高频体场长窗可在 TGV 64³ 包上用 `--case volume --steps 512 --sync`。每步取最慢进程，去掉首帧和十步预热后计算均值、P95、P99 和最大值。收尾用最慢进程的 `finalize_outputs`，运行加收尾先按进程求和再取最大。测试目录下的 `launch.json` 记录启动参数、进程绑定与选定的设备映射。`--mpi-options` 覆盖两版共用的 MPI 选项，未提供时沿用工作站配置。切换启动参数后另开结果目录，同参数的两版对照与同程序的参数对照分开统计。
   每种进程数只列一次。启动器非零退出、超时、MPI 异常退出、缺少目标终步或正常结束标记、同步或回读失败时，整批不计入性能统计。保留同名日志和 `<样本>.failed/` 内的输入、现场文件、启动参数、实际返回码、设备映射与程序摘要。失败目录可能包含全部已写场数据，重试前核对空间，另用新目录。MPI 退出异常另按[退出取证要求](stabilization_workflow.md)独立复测。
3. 单独构建 CUDA 目标 `lbm3d_field_io_trace`，在支持 GNU 链接包装的环境以四卡复放双截面、体场、表面，间隔一步、运行三步。逐进程核对 `FIELD_TRACE` 的写入次数、字节、空选区和首帧后的拓扑通信。串行打开每个科学场时，`open_s` 包括创建或重新打开，`write_s`、`flush_s` 和 `close_s` 分别记录 HDF5 调用。仅用于定位，不能替代生产计时或文件同步。
4. 测量大截面时，使用 `upper_corner` 和 `cell_counts` 均为 `384 352 8` 的 UniformFlow 包，自第 2 步改用 `--case slab --ranks 1 2`。同时写出 z=4、x=192 截面和体场。可在第 2 步任一案例追加 `--trace <lbm3d_field_io_trace>`，配对计时结束后按进程数各回放一次，核对内容、结构与每帧选区字节总量。`r<进程数>-trace.json` 中的 `segments` 统计单次写入内的逻辑连续区间，不能据此推算物理磁盘请求次数。

**处理共用输入。** 初次运行按依赖准备输入。T34 使用 T33 的包，T61 各模式自行准备小球。T29 需要 T28 完整结果，T30 各模式需要 T29。同一设置下完整 T28 包含结构检查，按需和定版计划均在 `covered` 中标出由 T28 覆盖的 `structure`。核对结构结果齐全后可省一次启动，独立保留 `thin`。T74 写包、剖析、汇总按顺序进行。T78、T80、T77 和故障注入可共用同一份合格的初态包，各自使用独立输出目录。

**限制验证程序本身的开销。** T28 同次遍历统计全域和三个界面带。T29 仅展开密度，仍校验四分量输入长度。T30 逐字节一致才复用同一时刻的摘要。T34 和 T61 边读边计算整场和逐层 SHA-256，仍核对 19 个分量、有效字节数和进程退出状态。T72 和 T75 顺序读取 HDF5 块，T75 逐块比较路径和原始字节。安装模板按批次计算摘要。不同候选不共享运行结果。

**核对资源收益。** 离线模拟可先确认命令数和断言。用户配置全量为 110 次程序启动，探针的 `probes`、`probe-fault`、`continuation` 合跑为 17 次。T83 全量为 58 次，`input` 和 `inlet` 合跑为 10 次。计数包含预检、预期拒绝、前处理和求解。实际节省的时间需在相同资源和并发条件下实测，分别记录墙钟、占卡时间、峰值内存和临时文件量。

**显存预留。** 安装模板的分层原生对照显式传入 `amrex.the_arena_init_size=0`，与用户配置的按需分配方式一致。T81 单独验证显式预留，容量与性能测试沿用各自规定的设置。

**修复与定版。** 对照上次候选清单和失败记录，先复现原问题，再验证受影响路径。整项目定版按[软件定版检查表](stabilization_workflow.md#软件定版检查表)核对全部证据。仅在同一候选相关源码、二进制、依赖、脚本、输入、判据、硬件和分区相符时复用。缺失或失效的证据要补测。未选中、未运行、历史参考和本次通过分别记录。

**曲壁通信诊断。** 改动 T74 的 IBM 计数、壁速或压力交换、质量路由及其回读时，保留普通反射检查，另用[曲壁 D48](../Benchmarks/CurvedWMLES/README.md)的四层包跑双卡 10 步预热、20 步采集。用测试构建的 `lbm3d_solver_contract`，沿用[分层案例诊断](../Source/README.md#自选分层案例的通信诊断)，设置 `physics.nu=0.000012 turbulence.model=smagorinsky turbulence.cs=0.16 wall.model=eb_wmles wall.law=pge`。用 `Tests/Core/T74_mpi_profile.py LOG --ranks 2 --levels 4 --ibm-odd batched` 核对四张路由表和壁面交换。切换为 `wall.law=spalding` 后压力交换应为零。普通方管不经过这两条路径。

## 球体规模

D 表示球直径除以最细层格宽。日常优先小球或 D48。需要规模验证时使用[五层 D96](../Benchmarks/RefinedSphere3D/generate_d96_box_wake.py)，直径 12、最细层格宽 0.125，L0 全域 192×96×96。各开放面设 12 格 L0 缓冲，重叠处只计一次。以下任务按改动独立选用。

- [T72](../Tests/Preprocess/T72_eb_scale.py) 用 1／2／4 rank 写包，由 4／1／2 rank 分别回读。双卡从四进程包推进两粗步。核查几何摘要、工作量和峰值内存。
- [T76](../Tests/Core/T76_d96_mapping.py) 的分层负载与通信检查遵循[默认分区原则](../Docs/LBM-project-constraints.md#默认分区)。与 T72 同轮时可读取已核验的 `np4/package`，单独选中时只准备一份同布局的 D96 包。当前执行范围见[默认分区下的选测](#默认分区下的选测)。

不生成或计算 D144、D192，不按旧调度脚本回放。历史报告与合成标量的格式检查可保留。D96 与旧规模的负载、表面离散和缓冲布局不同，不能直接比较耗时。该限制仅用于测试，不改变生产求解器。TGV 规模和 T16 方管 128／256／512 三档保持原规则，128 档效率仅供参考。

M3 的 `m3-windows` 重算冻结窗口。原单文件断点与跨版本 STL 对照仅用于历史复验。当前固定 STL、科学场及跨分区恢复分别使用安装案例、installed_fields 和 T77。命令与数据条件见 [M3 集成复核](../Tests/Reviews/les_main_20261219/M3.md)。T67、T80、T82 使用 `--two-gpu` 限制为 0、1 卡。T80 配套的 read_series_paraview.py 也要传同一选项，继续检查末帧落在采样整步和非整步的两条路径。T82 可将生产安装程序与 `--contract-solver <GPU构建目录>/lbm3d_solver_contract` 同用，仅原生 AMReX 参数用例改走测试入口。

T75、T84 加 `--two-gpu` 将原有 2→4 续算切换成 2→1。T17 的批次边界和截面改用双进程，T22 和 user_config 保留单、双进程对照。省略该开关保留各自完整矩阵。T84 可叠加 `--quick`。T77 使用 `--default-mapping-only --ranks 2 --read-ranks 1 --gpu-map 0,1 --repeats 1` 做短程正确性检查。四卡和性能验证另列。

## FW-H 人工参考

- `fwh-planar` 使用 [5 步平壁联合用例](../Tests/FWH/check_planar_les.py)，两卡复核模型、观察器、科学输出与 FW-H 扩展恢复，要求 CPU 前处理启用基准案例。


P2 人工参考与离线示例保留 A 至 D。生产归档由 P3、P5 联合多域及 P6 安装交付检查覆盖。

- `fwh-p2a` 运行 `python3 -B Tests/FWH/check_p2a.py`。
- `fwh-p2b` 运行 `python3 -B Tests/FWH/check_p2b.py --pvpython /path/to/pvpython`。需实际 [ParaView 环境](../Tests/FWH/README.md)，缺失时标待验证。
- `fwh-p2c` 运行 `python3 -B Tests/FWH/check_p2c.py`，依赖 NumPy 和 h5py，无需 ParaView。
- `fwh-p2d` 运行 `python3 -B Tests/FWH/check_p2d.py`，依赖 NumPy 和 h5py，无需 ParaView。
- `fwh-p3` 按[固定盒复现步骤](../Tests/FWH/README.md#p3-固定盒真实流场接入)使用关闭测试钩子的生产构建，执行真实采样、归档授权、断点扩展、离线修复、集体失败协调及跨块恢复六套脚本。R3 用单盒恢复 257 帧并追加一步。修改历史读写、分块或校验策略时另跑 [R3 性能矩阵](../Tests/FWH/P3_R3.md)。R1 采用双盒 16 步。R2 用 CPU 夹具、两卡四步故障副本和旧版科学场对照，回放与修复变更同样选中本项，P3 兼容性放行采用[已批准的互读组合](../Tests/FWH/P3_integration.md)，最多两卡。采样计划、发布、观察者、几何及运行脚本变更时选中，任务书、采样协议和验收台账变更也会选中。采样头文件另选 `82@probes`。两卡验证不抵扣四卡恢复。按专项资源许可，单独追加 `check_p3.py --restart-four`，只在从两卡断点恢复时启动四个 GPU 进程。
