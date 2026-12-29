# ExaFlow 0.2.0 工业交付验证计划

**状态为待授权执行。** 本计划以 `c893763d` 的代码与协议为依据。签收对象应是将来明确指定的提交、完整源码清单和由它生成的具体制品。增加文件也可能改变打包摘要。R09 的短回归不能作为未来候选的交付证明。

第一项决策是交付范围。若只交运行包，先完成下表 A、B、D、E、H。交付开发接口加 C，交付声学套件加 F，承诺完整风洞工作流还须加 G。每条路径均须在新路径取回并复跑。未满足一项时暂停对应声明，共用制品或协议失败时暂停全部依赖项。P1 物理签收、P2 集群任务、独立稳定化审查、定版和发布均须另行授权。

## 1　当前证据与兼容性

“已覆盖”仅指有对应开发证据，执行时仍按候选身份判断能否复用。依据为[首版基线](../BASELINE.md)、[支持清单](LBM-support.md)、[现行数据代次](../Source/README.md#数据代次)、[用户手册](../Examples/README.md)、[SDK 消费工程](../Tests/PackageConsumer/)与 [FW-H 安装说明](FWH-install.md)。

|对象|状态与已有证据|准入边界及回退|
|---|---|---|
|首版、历史风洞|版本不匹配。首版标签对应 3f0ac75e、0.1.0、V24 和 HDF5 V2。[P0.7 自动复跑](P0.7-independent-replay.md)仅指 V23/V24|旧脚本、旧环境别名、旧 32 帧数字只供原版本复现。旧分片读写、旧命令与旧输入键在现行路径已退役。使用历史安装只读重现，迁移须在新目录从原始几何、配置、布局和测点重建，禁改标志冒充迁移|
|现行默认案例|已覆盖。0.2.0、LBM3D_CASE_V25、Manifest 首行末尾 storage=mpio、块身份 LBM3D_HDF5_2。T83 有错误输入和损坏拒绝证据|Header、Manifest、Complete 和所有数据文件整包保留。曲面密度还需 SurfaceSupportV2。auto 与 mpio 都用同步 MPIO。试用 VISMF 与 IFAB 不纳入。旧 V24 即便用 MPIO 也要重新生成|
|精确恢复|已覆盖限定工况。普通 LBM3D_RESTART_HDF5_3、mpio、storage=2，联合 LBM3D_JOINT_3 mpio。探针 LBM3D_PROBES_V2，独立通道统计 CHANNEL_AA2。R08 有半速四层 36,900 粗步跨卡对照|核对 Complete、头校验、各层身份和绝对步、dt、模型及嵌入包头。旧 HDF5 V2 说明不能用于当前恢复。壁律、采样高度或代次不匹配，退回新包初态。父档或授权前缀不全即阻断续算|
|科学场|已覆盖指定工程样本，待补证目标读端。XDMF/HDF5 快照布局 4、序列 5。Plotfile 与 CGNS 发布清单 EXAFLOW_VOLUME_2|同步 MPIO 文件核对 512 B 用户块和根属性 exaflow_mpio 为 uint8 标量 2。保留 XML 相对路径和数据对，分片格式保留全目录。只有已发布精确断点可续算|
|运行包、SDK|R09 解包短模板、R00 外部消费者有开发证据。目标环境全套重装、真实浏览器和独立人员上手待补证|生产只用 bin/exaflow_preprocess 与 bin/exaflow。验证区的同名程序带测试钩子。SDK 0.2.0 EXACT 要重新编译调用方。退役 Driver.H、EbWallGuard.H、旧生产命令残留，或目标机实际借用旧库均阻断|
|声学|EXAFLOW_FWH_V2、生成端 exaflow-0.2.0、可选积分进程 FWH2。人工示例、生产采样、授权恢复分别判定|独立回放可脱离求解器。风洞脚本和原生修复有额外依赖，运行包单独交付不包含整条链。未授权修复、旧分片、任意曲壁或联合多域修复均不得承诺|
|物理与规模|[现有范围](LBM-support.md)中 TGV、平壁统计、固定体短窗各有限定条件。曲壁网格敏感性仍在，P1 暂停，P2 待验|原速 D48 PGE 第 8190 粗步首次 Ma ≥ 0.3，峰值 0.320113，阻断该工况长窗声明。降速软件证据不得替代。历史四层 16³ 密度未达标项保留|

## 2　风险顺序、责任和预算

工为工程与声学，算为高性能计算，数为数值算法，架为总体架构师。斜线左侧执行，右侧独立复核。各行估计为首次无故障墙钟，含记录复核，未含排队、取回大档和失败重做。先无卡再单卡、双卡，四卡仅在所选检查确实需要时使用。所有行当前均无执行授权。

|批次、制品与权限|执行 / 复核|未来入口与依赖|估时及资源|判定与失败处置|
|---|---|---|---|---|
|A 共用身份，普通工程授权|架 / 算|锁定源码、三构建、工具链及输入，按 §3 同源检查|0.5～1 h，CPU 8～12 核，0 卡|四类摘要一致且可追溯，依赖混用或缺记录则拒绝组合，重建受影响候选|
|B 运行包，普通工程授权|算 / 工|隔离解包、目标机动态依赖、installed_delivery.sh、手册|0.5～1 h，0→1 卡|生产命令、模板、离线链接与可选依赖缺失路径符合 §3。隐式回源或越权用卡即停止|
|C 两套 SDK，另列接口范围|算 / 数|独立完整安装和 PackageConsumer，需配套 AMReX、CMake、MPI、CUDA|0.5～1.5 h，CPU 及 1～2 卡|两后端头、链接、运行与错配拒绝均完整。缺 MPI 子项或借用构建树则该后端待补证|
|D 安装生产程序与验证组件，普通工程授权|工 / 算|T83、标准三例、拒绝与故障现场，需 §3 工具及隔离目录|0.5～1 h，1～4 卡|旧版、缺项、超限须按原因拒绝，无伪成功。非零退出保全命令、首错、rank 和 PID，回到原场景|
|E 用户空目录主链，普通工程授权|工 / 数|§4，双卡首段、单卡续算和对照，HDF5、ParaView|0.5～1 h，1～2 卡|AA、时钟、探针、截面、父档通过。任何差异暂停恢复或场交付，先查第一不同步|
|F 独立 FW-H，声学工程授权|工 / 数|§5，独立 Python 环境、人工和真实档。修复须再明确范围|0.5～1.5 h，离线 0 卡，实流 1～2 卡|核对帧、窗口、压力与错误拒绝。解码失败先保全原档，仅在新位置取回有效副本|
|G 当前风洞复跑，另列整链授权|工 / 架，数复核量纲|§5，候选配套工具、B/C/D 与三类负例|1.5～3 h，1～2 卡，细步补测另估|同版重新生成，采样开关与跨卡对照通过。旧 P0.7 不能递补，不具备配套工具则整链阻断|
|H 取回与维护演练，普通工程授权|非制品作者 / 架|§6，独立空目录、只读原档、目标存储|0.5～1 h，0～2 卡|能按索引取回、复读、恢复及定位首错。缺件即退回制品负责人重新归档|

## 3　环境、安装和接口

以下命令是未来执行入口。使用已授权的隔离 Linux 工作站。源码目录、安装介质、运行目录、归档分别放置。记录提交、未提交差异、未跟踪文件、输入、工具与依赖摘要。候选不允许混入无关文件。按实际任务核对可用空间、配额、主机和设备内存，含临时镜像与保留父档的共同峰值。每次选新目标，不覆盖工作站 current、生产前缀或历史安装。

1. **构建端。** 按[运行包候选](../Tools/regression_selection.md#运行包候选)中的三条 `runtime_candidate.py build` 命令，在同一冻结源码上分别创建树外新 Ninja 目录 CPU、GPU 和 TEST。Release、三维 DOUBLE MPI AMReX、Parallel HDF5、FP32 偏差。CPU 要 OpenMP、EB、MPI_THREAD_MULTIPLE 和基准模板。CUDA 生产与验证分别关闭、开启 LBM_ENABLE_TEST_HOOKS，核对目标架构与 EB2 头，V100 为 sm_70。记录编译器、驱动、CUDA、MPI、HDF5、AMReX 版本、静态链接来源、编译参数与可选开关。以[后端约束](../cmake/LBM3DBackend.cmake)核对配置和进程实际 MPI 线程级别。
2. **组包。** 在源码仍可读时依次执行 `python3 -B Tools/runtime_candidate.py check "$CPU" "$GPU" "$TEST"` 和 `bash Tools/package_runtime.sh "$CPU" "$GPU" "$TEST" "$OUTPUT"`。保存三份 runtime-candidate.json、外部 tar 摘要、candidate.txt、runtime.txt 和 SHA256SUMS。已有二进制不能补签。不把测试构建当作生产程序或 SDK。
3. **消费端。** 只挂载核过摘要的解包目录、目标机依赖和新工作区。以绝对路径 R 指向解包的 exaflow。先核外部摘要，解包后执行 `(cd "$R" && sha256sum -c SHA256SUMS)`。核对 command -v、实际路径、ELF RPATH/RUNPATH、链接器解析和实际加载的 MPI、CUDA、HDF5。逐个核查 runtime.txt 所列六个程序，静态库用链接记录核实。撤下源码、编译目录、旧前缀、个人配置及用户 Python 路径，保留调度环境。运行包本身不得借用旧 env.sh、工作站绝对路径或开发目录。区分构建记录中的路径和运行时必需的路径。
4. **生产回归。** 在独立测试目录从外部调用 `bash "$S/Tests/Core/installed_delivery.sh" "$R"`，S 为同版验证资料根。先确定 Linux、Open MPI、bubblewrap、脚本绑定路径和设备 0 可用且获分配。与纯用户路径分别留证。核对完整模板、配置日志、路径复用、参数缺失、位置参数、额外赋值被拒绝且未生成目标。实测离线链接、RunReport.html 和通道统计的合并、缺秩及导出。无 Python 时基本生产命令仍应可用。无 CGNS 时显式请求应报不支持，若交付 CGNS 需独立验证 64 位 ADF、可选库隔离及读端。未交付声学修复或 GPU 积分组件不能妨碍普通 CPU 回放。
5. **SDK 单独消费。** 用两份独立配置且完整构建的生产 CPU、CUDA 工程，分别 `cmake --install "$BUILD" --prefix "$PREFIX"`，不与运行包或另一后端叠装。复制完整 Tests/PackageConsumer 到树外，再屏蔽源码及旧构建。按[外部调用示例](../Source/README.md)设置对应 C++ 编译器与 CUDA 工具链，每种后端使用独立 BUILD、PREFIX、AMReX_DIR 和 EXT。LIBDIR 取实际安装的 lib 或 lib64，MPIEXEC 取匹配的绝对路径。

   ```bash
   # BACKEND 取 CPU 或 CUDA，CXX 为生产构建的 C++ 编译器。
   compiler=(-DCMAKE_CXX_COMPILER="$CXX")
   if [[ "$BACKEND" == CUDA ]]; then
     compiler+=(-DCMAKE_CUDA_COMPILER="$NVCC" -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH")
   fi
   cmake -S "$CONSUMER" -B "$EXT" -DCMAKE_BUILD_TYPE=Release "${compiler[@]}" \
     -DLBM3D_DIR="$PREFIX/$LIBDIR/cmake/LBM3D" \
     -DAMReX_DIR="$AMReX_DIR" -DLBM3D_TEST_MPIEXEC="$MPIEXEC"
   cmake --build "$EXT" --parallel 4
   ctest --test-dir "$EXT" -N
   ctest --test-dir "$EXT" --output-on-failure -j 1
   ```

   核查 CMake 缓存和最终链接。当前有 MPI 启动器时 CPU 4 项、CUDA 14 项，含双秩定向拒绝。逐头独立编译，覆盖写包回读、回调失败、AA 奇偶、观察者、层级、IBM 和 FW-H 链接。另以明确绑卡双秩运行单层、层级消费者，检查空拥有者和跨秩交换。接口用 WritePackedState、ReadStateViews，回调视图不得越期。单独给错后端、精度、版本、串行 HDF5，要求配置失败且指向原因。安装目标不得使下游额外依赖可选 CGNS。
6. **合同与调度。** 在 S 启动 `python3 -B Tests/Core/T83_package_contract.py "$R/bin/exaflow_preprocess" "$R/bin/exaflow" --default-mapping-only`，超限稀疏元数据另加 `--oversized-metadata`，先核文件系统与配额。T83 需要测试树内的模板与包装器，不计为脱离源码的用户试验。标准验证从另一个空目录在 MPI 外执行 `python3 "$R/verification/bin/exaflow_verify.py" check-01`，需 Python ≥3.10、NumPy、h5py、单台 Linux 的 0～3 全卡已独占且原环境无掩码。禁止清除调度掩码以满足脚本。资源不合时记录待补证。小球 1/2/4 秩、两步的六次恢复只做预检，另须 E 真实续算。

## 4　从空目录走通建包、双卡推进、跨卡恢复与场回读

以下为按[首次运行](../Examples/README.md#第一次运行)设计的验收副本。使用同一节点、Open MPI 和作业分配的共享双卡掩码。核对 local rank、CPU 核、主机名、GPU UUID、显存余量、MPI 与调度日志。包装器只取掩码子集，一秩一卡。若调度器已给每个进程单独设卡，改用站点启动器并逐秩确认，不套用共享掩码示例。省略分区与权重参数。

1. 在新工作区复制 `"$R/share/exaflow/UniformFlow"` 为 flow 并进入。另存原始输入。由原 run.inputs 派生 direct.inputs，改绝对末步为 150，探针文件名改为 direct.csv。三个输入分别追加下表所需项，已有键就地替换一次，不能重复给键。三个输入均设 `plane.axis = y`、`plane.cell_index = 0` 和 `log.resource_usage = 1`。其余物性与原模板相同，保留同一个只读案例包。

   |配置|卡数、步号|checkpoint.prefix|plane.output|探针|
   |---|---|---|---|---|
   |run.inputs|2，0→100|state|start_y|centerline.csv|
   |restart.inputs|1，state_100→150|continuation|next_y|centerline-resumed.csv|
   |direct.inputs|1，0→150|direct|direct_y|direct.csv|

2. 以下命令使用 Bash，所有路径为绝对路径。每条预检须返回零并出现 CONFIG_OK，失败即停。预检不应创建目标，不能据此判定内存或稳定性已通过。

   ```bash
   set -euo pipefail
   bind="$R/verification/share/exaflow/benchmarks/TGV3D/rank_gpu.py"
   mpiexec -n 2 "$R/bin/exaflow_preprocess" --check-config preprocess.inputs >pre-check.log 2>&1
   grep -q CONFIG_OK pre-check.log
   mpiexec -n 2 "$R/bin/exaflow_preprocess" --config preprocess.inputs >pre.log 2>&1
   grep -q '# completed package=' pre.log
   test -f package/Complete
   flow_segment() {
     mpiexec -n "$1" python3 -B "$bind" "$R/bin/exaflow" --check-config "$2.inputs" >"$2-check.log" 2>&1
     grep -q CONFIG_OK "$2-check.log"
     mpiexec -n "$1" python3 -B "$bind" "$R/bin/exaflow" --config "$2.inputs" >"$2.log" 2>&1
     grep -q '# completed' "$2.log"
   }
   flow_segment 2 run
   find package state_100 -type f -print0 | sort -z | xargs -0 sha256sum >parent.sha256
   flow_segment 1 restart
   flow_segment 1 direct
   sha256sum -c parent.sha256
   ```

3. 核对生成的有效配置记录、返回码、V25 及每份断点的头、完成标记、绝对步和身份。按 `Tools/verification/compare_state.cpp` 调用 `"$R/verification/bin/lbm3d_compare_state" continuation_150/AA_0/State.h5 direct_150/AA_0/State.h5 "$(sed -n '2p' continuation_150/Header)" "$(sed -n '2p' direct_150/Header)"`。要求原始 AA 逐位相同，探针严格按授权段取 30+15 行，对齐直算的 45 行，三个点每十步依次出现，100 不重复，续段始于 110。Ma < 0.3、物理分布与密度为正，按原契约检查守恒、稳定性和有效步。
4. 用验证目录 TGV3D 下的 `plane_hdf5.py` 调用 `plane_rows(Path("next_y.xdmf"))`，与 direct_y 按格点键比，检查 j=0 的 128×64 行、密度和三速度，和均匀流初值核对。用 ParaView XDMF 3 独立查拓扑、表示位置、时间和相对链接。只读 HDF5 不能证明 XML 正确。若承诺分层、曲面或序列，另按[科学场回读](../Tools/regression_selection.md)执行 T78～T80，逐帧核标记、覆盖掩码、NaN、质心与结束发布。
5. 在私有副本验证缺失 Complete、损坏头、不匹配模型、占用输出名和不可写目录。要求明确拒绝、各秩一致退出、无伪发布、有效父档未变。原场景出错时保留原始命令及分秩状态，不把 AMReX finalized 当作启动器成功。

## 5　离线声学和固定体工作流

**F，单独安装和回放。** 同源资料根下运行 `python3 -B Tools/package_fwh.py "$OUT/exaflow-fwh.tar.gz"`。按[安装说明](FWH-install.md)核包，在独立 CPython 3.10 虚拟环境离线安装 NumPy 1.26.4、h5py 3.12.1。解包目录执行 `"$PY" -IB install.py "$K"`，K 为不存在的新前缀。将 K/bin 置于 PATH 最前。在无开发树、求解器、MPI、网络及 GPU 的环境中复制 fixed 和 rotor 示例，各自在新副本执行以下命令。

```bash
fwh-replay fwh.xdmf
fwh --estimate job.inputs pressure.csv
fwh --check-config job.inputs pressure.csv
fwh --numpy job.inputs pressure.csv
```

核对完整载荷、几何、接收有效窗、标签与 CSV 及侧车摘要。固定盒与双桨是人工样本。真实流场必须另取同版可追溯生产档，在新目录只读回放并核对压力。可由交付方提供，或取自已获授权的 G。

下列两组均包含归档修复，P4 的 Mixed 分支也会调用 repair.py。**仅在获得隔离修复试验授权后**，才在同版验证资料根目录执行。先核对原生工具路径与摘要，防止借用旧安装。未获授权时跳过两组，记录剩余缺口。

```bash
export PATH="$R/bin:$PATH"
test "$(command -v exaflow_fwh_pack)" = "$R/bin/exaflow_fwh_pack" || exit 1
python3 -B Tests/FWH/check_p4_delivery.py "$R"
python3 -B Tests/FWH/check_p6_delivery.py --python "$PY" --archive "$OUT/exaflow-fwh.tar.gz" \
  --preprocess "$R/bin/exaflow_preprocess" --solver "$R/bin/exaflow"
```

仅在授权测试副本中以 `--with-repair` 安装修复入口并提供同版 exaflow_fwh_pack、MPI 与 Parallel HDF5。先按 [repair.py](../Postprocess/FWH/repair.py) 查普通断点、模型白名单、原路径非软链父档、授权行和未占用目标。只复制完整授权前缀，复读新入口。人工、旧代、联合多域及当前白名单之外的 eb_wmles 均不得使用此途径。结果写出失败时换新目标重算压力，禁止修改声源。

**G，当前版本独立演练。** [P0.7](P0.7-independent-replay.md) 仅提供历史判据。要复现全部操作，另交同版只读 [Tools/AcousticTunnel](../Tools/AcousticTunnel/README.md) 和按原相对层级放置的 Postprocess/FWH/mpio.py。plan.py 通过相对路径读取它。缺此依赖时不可声称只靠运行包就能走通风洞。使用独立工作目录 W、可写且支持硬链接的文件系统，PATH 仅引入验明的生产与声学命令。两张不同的已分配数字设备编号按原调度掩码传入，禁止借用旧部署。

```bash
cd "$S/Tools/AcousticTunnel"
B="$W/B"
python3 -B plan.py trial.json "$R/share/exaflow" "$B"
python3 -B workflow.py flow "$B"
python3 -B workflow.py listen "$B"
python3 -B report.py "$B"
python3 -B workflow.py restart "$B"
python3 -B workflow.py compare "$B"
python3 -B workflow.py move "$B"
python3 -B report.py "$B" --full
python3 -B view.py "$B"
```

- B 先验单位、相似性、粗细时钟、CPU 与求解预检、budget.json，再查两面 1～32 帧。C 只在 B 做，独立核关闭采样至 29、双卡桥段至 30、单卡恢复至 32。对 29、32 步的各层 AA、奇步尾部及索引逐位比较。核段首 0/29/30，恢复归档已包含授权前缀，不再次拼接。封存前后核父档 HDF5 和 XML 摘要，比较连续与恢复压力 CSV，改测点不得重解流场。
- D 复制试验单，改 velocity_m_s 为 10.0，在新目录重新 plan、flow、listen、report、view。STL 单位错误、频率分辨率不足和测点入包络三例应按相应原因失败。分别查压力与力矩量纲、质心密度、时频转换、有限性、帧次、有效接收窗和独立重算。固壁与盒面不可相加，直接选频不代表整段频带可信。
- 按[技术协议](P0-static-acoustic-tunnel.md)保留已有阈值。开发端细步证据必须同源、同输入、同模型；若无法复用，另授权 `verify_substeps.py` 用同源 Ninja CUDA 构建在独立目录核对 B、D 的 64/128/256 个细步和终态 AA。D 的普通 report.py 不读取 observed/solve.log，须单独核对其细步记录。没有细步数据时保留 fine_coverage=false。只看 --full 或历史报告不能补证。

## 6　取回、失败与决策

每批保留新建路径清单、提交、候选和依赖摘要、设备与调度记录、命令、退出状态、分秩日志、有效输入、表格、误差及资源峰值。保存所选范围的案例包、全部断点、探针段清单、XML/HDF5 对、场序列、报告和复核记录。按原结构取回到空环境，核清单和额外文件，再读一帧、一段探针并实际续算。含声学交付时另存声源父链、测点和压力，并取回复读一份压力结果。断点要求父档的原绝对路径时，仅在独立环境重建该路径；无法提供则阻断恢复。检查用户能从安装说明找到版本、预检、续算、错误定位、回退与维护入口。

失败时记录首个异常、真实退出码、触发配置、最后已发布步骤与父档是否改变。发生 MPI 退出异常时补留启动器、PID、PMIx 和进程回收证据。R03 单秩方管和早期双卡场输出曾异常退出，后续未复现，仍保留风险。保全原件后用新编号复验。回退只切回相互匹配的旧程序、依赖、配置和完整数据集合。路径冲突、取回缺件或跨代读写不能用覆盖、强行修复或静默改驱动解决。

|结论责任|当前缺口与下一决策|
|---|---|
|软件工程，架构师汇总|当前有开发验收记录。待实际目标用户、环境、清洁前缀和同一交付候选取回复跑。依据每行输出分别记通过、拒绝、待补证、未覆盖，不能合成正式定版|
|P1，用户负责物理验收|先独立验证载荷、壁压、尾迹，再按测点、方向和频带验证声压，量化网格、时间步、边界、积分面和统计窗影响。先处理原速越限，不据短窗签发绝对声级、长期载荷或排名|
|P2，集群另行授权|按[多节点目标](../LBM3D实施任务.md#多节点扩展验证)在至少 10 个 GPU 节点连续至少 1 小时。先验证实际节点与非连续进程映射、默认分区、逐位一致及恢复，再测强弱扩展、采集、共享存储吞吐与尾延迟、故障传播和 CPU 回放。单机四卡 [T76 默认分区](../Source/README.md#静态分区的专项验证)及 T74 诊断不替代多节点验证|
|用户决定|选择交付范围和候选标识、目标机及依赖组合、普通验证预算与权限，另定是否包含授权修复、P1 和 P2。按本计划本身不启动任何一项执行工作|
