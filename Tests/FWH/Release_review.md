# 固定可渗透面 FW-H 前后处理正式定版审查

**限定范围代码可定版**　固定可渗透面采集及独立声学后处理在本机一至两卡的功能、部署和恢复检查通过。没有遗留的专项阻断项。正式扩展、共享存储、工程物理和整机发行仍待验证。

## 候选与范围

2026-12-17，本地工作站 10.32.2.11。以 codex/lbm3d-current 工作区为准，HEAD 为 b89c993be6e655edf62d6675d7ef1f3c44e4e698。FW-H 有未跟踪文件，单独检出 HEAD 无法还原本次候选。按[源码及测试输入清单](Release_candidate.sha256)逐文件识别，清单不自签。[原候选](E4_candidate.sha256)的 449 项在修改前逐项核对。修复后的差异仅涉及下表所述的读者、测试、打包和文档，没有更改求解器数值路径、插值模板、积分公式、用户输入键或 HDF5 布局。Chen 2006 对照标签指向 6d4c87c，本轮不作层间算法和推进性能对照。未提交、打标签或对外发布。

覆盖固定长方体、轴向圆柱、球、隐函数，跨层组合及预检，在线采样、批量写卷、断点授权与跨分区恢复，静止观测点 CSV 和三维时域、选频后处理。基本运行不依赖 Python，独立归档复查脚本需要 NumPy 和 h5py。

## 发现、复现与处置

| 优先级和来源 | 调查与原行为 | 处置及复验 |
| --- | --- | --- |
| P1，原候选归档校验分歧 | 对标准 sound-long 副本分别改写 Complete，保留 H5，指定 wake。帧数 1_09 时 Python/MPI 退出 0/1，帧数 109 后附井号注释时为 1/0，组列表 0bad wake 时为 1/0。完整校验应均拒绝。这三项没有改变正常样本值 | [Series.cpp](../../Acoustics/Series.cpp#L168) 分离配置和清单语法，[组名校验](../../Acoustics/Series.cpp#L328)覆盖整张名单。[read_fwh.py](../../Tools/read_fwh.py#L85)限制十进制整数和字段分隔。三次复测均为 1/1。合法输入文件继续支持注释。新增[损坏回归](check_integrity.py#L257)含额外空格。原 MPI 二进制在新回归中退出与期望不符，测试返回 1 |
| P1，原交付检查缺口 | [打包脚本](../../Tools/package_runtime.sh#L41)未单独断言必需 CSV，[隔离回放](../Core/installed_delivery.sh#L8)漏掉 FW-H。实包带有 CSV | 补必需文件检查。默认和短模式均保留 FW-H 的完整 27 步，专项 --fwh 仅回放该模板。首次隔离把物理编号直接作为容器内编号，求解预检退出 6。只绑定物理卡 2 并使用内部编号 0 后通过 |
| P2，原文档及审查覆盖 | [实施任务](../../LBM3D实施任务.md#L29)漏列 V3，[交付模板枚举](../../Tools/stabilization_workflow.md#L104)漏列 FWH | 同步版本与模板名。V1/V2 旧段只能报告 legacy_missing_digest，不能提供 V3 校验保证 |
| 审查环境，首次失败 | 规模脚本会调用 CUDA 准备 TGV 归档，与 PackageConsumer 同时占卡，两个进程各申请 24375 MiB 时仅余约 7.3 GiB。规模脚本退出 1，CTest 第 3 项失败 | 串行独立复跑，不修改内存参数。清单还原初测中 14 项通用单测因缺少 SquareDuctScaling JSON 出错，补齐后 43/43 通过 |

## 架构和数值边界

- CPU 前处理依赖 AMReX EB2，切面和组合分开。跨块按所有权交换，非空块[目录](../../Source/Preprocess/FwhLayout.cpp#L59)以每块 5 个 int64 汇集，目录在每个 rank 复制。规模随有效块数增长。若目录主导内存，再评估分布式前缀索引。[预检](../../Source/Preprocess/FwhPreflight.cpp#L177)区分同层模板与 WLS-8，检查切格、实体和海绵支撑。WLS 可有负权重，验收不承诺单调性。
- [采样计划](../../Source/Application/FwhPlan.cpp)与[执行](../../Source/Application/FwhSampling.cpp#L61)分离。按组时钟启动，物理读取器解释 AA，按需交换四个宏观量。主机暂存、非阻塞收发与本地计算分开，在导入前等待。未引入整场常驻宏观量。按实际映射重建路由，空参与方也须遵守集合调用顺序。
- [批长和窗口预算](../../Source/Application/FwhOutput.cpp#L47)、[并行写卷](../../Source/Application/FwhSeries.cpp#L71)、[恢复](../../Source/Application/FwhRestart.cpp#L502)各有独立职责。先封卷再发布 Complete，按授权前缀恢复。残片不能代替已发布段。校验用于发现意外损坏，不能认证恶意替换。结果发布依赖目标文件系统支持同目录硬链接。
- [独立声学目标](../../Acoustics/CMakeLists.txt)只需要 MPI 和 Parallel HDF5，项目内共享纯 C++ 的 FwhIntegrity.H 协议头。Source 边界脚本不覆盖 Acoustics，因此另验独立编译及链接。跨分区按面元 ID 分批交换，计数和偏移仍随 rank 数增长。[资源估计](../../Acoustics/Resources.cpp#L153)不包含 MPI、HDF5 的全部内部开销。小型配置与 Complete 在根进程先整份读取再检查长度，超大或不可信文本仍有内存风险。面向外部归档服务前应在读取前限长并统一 MPI 错误处理。当前部署按项目生成的小型清单验收。

## 构建、证据与交付检查

环境为两张 Tesla V100-SXM2-32GB，物理编号 2、3，驱动 535.309.01，CUDA 12.2.140，Open MPI 4.1.2，CMake 3.30.9，Parallel HDF5 1.14.6。AMReX 26.11 采用独立的三维双精度 CPU MPI/OpenMP EB 和 CUDA/MPI 安装。设备 UUID、测试计时、误差、归档摘要见[紧凑记录](Release_results.json)。未经确认全窗口独占。

- 修改前干净构建三个 Release 目录。FP32 分布存储打开，生产 CPU 与 CUDA 钩子关闭，验证目录打开，CUDA 架构 70。修复后重编受影响的 Series.cpp 并重新链接 lbm3d_post，独立空目录再构建声学程序。Ninja 记录的项目文件数依次为 CPU 110、生产 CUDA 含验收目标 174、验证 CUDA 175、独立后处理 8，清单外依赖为零。h5cc 最小探测仍有警告，实际链接并行静态库且真实 MPIO 测试可用。隔离环境可选 PSM 插件缺库，不影响本机共享内存通信。
- [Runtime](Release_runtime.sha256) 的 44 项与两个安装清单并集相同。[解包](Release_bundle.sha256) 50 项通过 SHA-256，另有自校验清单。相对本次初包，仅 lbm3d_post 和 Tools/read_fwh.py 两项 Runtime 内容改变。不同目录重编的 CPU 前处理和 CUDA 主程序摘要与 E4 有差异，验收采用本次实际安装件。clang-format 23.1.5 检查 FW-H、Acoustics 及专项测试 C++，Ruff 0.17.6 检查 43 个 Python 文件，两个改动的 shell 脚本经 bash -n。无暂存提交。
- 软件包使用方从单独安装的 SDK 配置。CPU 库配 CUDA AMReX、CUDA 库配 CPU AMReX 均在配置阶段拒绝，诊断指明所需后端。独立声学程序以两进程校验 109 帧通过。未要求验证或发布串行研究驱动。
- 隔离环境隐藏源码、构建目录、用户家目录、编译器、CMake 和 Python。检查每份预检不新增目录项，运行后检查必需结果。标准模板六份输入及 CSV、说明均从解包目录复制。

| 标准输入 | 组件和进程数 | 验收输出 |
| --- | --- | --- |
| preprocess.inputs | CPU 前处理 2 | package-fwh/Complete、Fwh/Geometry.h5、Geometry.xdmf |
| run.inputs | 生产求解 1 | state_26/Complete、FwhSegments、sound-01/Complete |
| continue.inputs | 生产求解 1 | sound-02/Complete，4 帧接续，含父段共 9 帧 |
| acoustic.inputs | 生产求解 1 | sound-long/Complete，共 109 帧 |
| post.inputs | 声学 2 | --verify 整段校验，pressure.h5 |
| frequency.inputs | 声学 2 | spectrum.h5 |

ParaView pvpython 实读初包及修复后解包的 XDMF。球 776、远面 2048、近面 1536、隐式面 3577、圆柱 1560 个多边形。逐面核对面和质心上的 ID、层级、分片、面积及法向。构建前后负责几何的程序和模板摘要一致。

## 并行诊断

[采样扫参](measure_output.py)使用 32³ TGV、6402 行、51180 个权重、两进程、48 步。三次轮换共 12 条样本按稳定 ID 重排后具有同一 SHA-256。下列数值是各卷最大 rank 时间求和后取三轮中位数，单位 ms。不同计时区间不应直接相加估计推进开销。

| 分区 | 批长 / 每卷上限 | 分卷 / 实际批次 | 两 rank 行数 | 远程源计数 | 存储 | 封卷 |
| --- | --- | --- | --- | --- | --- | --- |
| 默认 | 8 / 64 | 1 / 4 | 3205、3197 | 327 | 38.46 | 22.09 |
| weighted_knapsack | 8 / 64 | 1 / 4 | 4229、2173 | 1106 | 49.89 | 61.52 |
| weighted_knapsack | 2 / 64 | 1 / 13 | 4229、2173 | 1106 | 59.16 | 58.87 |
| weighted_knapsack | 2 / 3 | 9 / 17 | 4229、2173 | 1106 | 84.12 | 338.76 |

最大/平均面元负载分别为 1.001 和 1.321。后者远程源数约为前者的 3.38 倍，最大单端发送 813 对 167。在这组网格上，优先避免频繁封卷，联合检查流场块与采样面负载。不能据此改变所有工况的分区默认值。小卷导致元数据操作和关闭次数增加。字段写入记录到真实集合模式，未见降级原因码。未测共享存储上的目录争用。

[声学对照](measure_scale.py)在同一套归档上分别运行本次初包和修复包。4 组预检均通过，7 组积分的每个数据集按名称、形状、类型和值计算摘要，新旧版本逐组相同。跨分区 16 点时域中，单进程 6144 面元、双进程各 3072 面元，程序内部时间 214.46 和 159.50 ms，单次观测加速 1.34 倍、双进程效率约 67%。双进程历史交换 278528 字节。时域积分和输出分别 85.85 和 16.39 ms，4 频点积分和输出分别 161.41 和 5.80 ms。本组每进程最大 RSS 为 36360 KiB。只用于定位多观测点积分与小卷开销，不能据此判定性能回归或正式强扩展。

16 点跨分区预检首轮初包 80.09 ms，修复包 548.77 ms。后者的 open_s 占 509.06 ms，包含配置、归档打开及前期准备，不能单独归因于 HDF5。用 check_rebind.fixture 重建一套小归档，再以 measure_scale.measure 的 changed、16、check 参数交错三轮。修复包总耗时 61.99～73.02 ms，初包 57.37～81.52 ms，两版本 open_s 均在 17.47～26.45 ms。延迟尖峰未复现，保留原值。若目标机重复出现，再分拆文件打开、元数据、进程等待耗时。

## 功能判定和复验范围

下表各脚本预期及复测退出码均为 0。负例要求被测程序返回非零，检查诊断且不发布无效结果。首轮故障见前文。两轮包中前处理、求解及验证程序和示例完全一致，采样写盘及断点专项沿用本次初包实测。修复影响两个读取器，版本、完整性、长轴、隔离示例、跨层、迁移和声学结果在修复包重测。check_controls 的整组测试运行于初包，未在修复包整组重跑。

| 检查 | 证据和结论 |
| --- | --- |
| SDK、独立性 | 安装后 CPU CTest 2/2，CUDA 串行复测 10/10。反向依赖配置均拒绝。两套生产程序关闭测试钩子。隔离示例六项预检及运行返回 0 |
| check_controls、check_storage | 关闭采样、空参与方、两种时钟、未满卷、双进程短写、空间预算边界、尾卷发布失败。用故障注入，无需写满磁盘 |
| check_restart --light | 199 秒。L2 第 100～104 步接 105～108，1→2、2→1 非均匀数据，单帧断点、AA 单独恢复、分支和窗口规则、空前缀。钩子在断点标记前退出，2→2 从已发布断点恢复。损坏祖先、缺卷和断链均被拒绝 |
| check_versions、check_integrity、check_axis_budget | V1/V2 重排、授权前缀、非法混链、V3 结构和完整校验，包含新损坏回归、时间轴第 4096 帧破坏、长 CSV 和绝对步 2^53 边界 |
| check_seams | 两轮报告完全一致。9 个几何案例逐边复核及子面覆盖，面积向量和一次矩最大残差为 4.44e-16 和 1.01e-15，权重与独立线性代数重构最大差 2.00e-15。最大权重绝对值之和 1.138。混合层 24 帧宏观量最大差 1.78e-15。L0 158 行、远程源 49，L1 24 行且有一个空 rank。二、四阶及频域重启与并行结果差异均低于 3.3e-19。另验切格、海绵拒绝 |
| check_delivery | 旧版真实程序生成子布局 2，当前程序读历史序列并明确缺少旧摘要，拒绝不兼容的包或断点。新序列搬迁后独立回读，损坏样本后双读者拒绝，从可信副本恢复再通过。标准均匀场最大宏观量误差 6.99e-10，面积闭合和净质量通量残差均为 0。时域和频域峰值约为 6.03e-12、2.02e-12，只用于均匀场残余量检查 |

## 审查边界和后续门槛

- **未运行**　未重跑无改动的整机核心 T08～T82 全矩阵、全套其他示例和模型物理试验。通用检查以本次依赖、安装、单测及 FW-H 专项路径为限。未做独立解析源、传播收敛或工程测量的重新验收。既有研究记录没有作为本次物理通过证据。
- **受限跳过**　用户限本地两卡和轻量测试，未做 T16 三档 1/2/4 卡强弱扩展、四卡异常退出取证、长时独占、跨节点或共享存储压测。performance_eligible=false。正式性能验收须在目标机器固定分块和对照，核实 UUID 及全窗口独占，三轮交错，另测每 rank 内存、通信、实际 I/O 驱动和故障传播。
- **不适用**　静止可渗透面以外的旋翼、运动面、固壁黏性牵引、四极子、二维模型、滑移接口和研究型 VLES 均未申报。此次无 AA、Halo、碰撞、层间模型或断点后端修改。
- **发布前**　把候选清单涉及的未跟踪源码、示例和测试纳入版本控制，复核删除项及暂存差异，在干净检出中复核同一清单。发布构建需随包重建二进制摘要。单机专项结论不授权对外发行。
## 复现

以项目根为工作目录。HF 指向含 unified/amcpu、deps/amrex 和 deps/hdf5 的独立依赖前缀。预先装入系统 Open MPI、CUDA、Python 测试依赖和上述工具版本。使用全新的输出目录，串行调度各个测试。旧版运行目录 LEGACY 需要保留 [E4 记录](E4_results.json)中两个旧程序及其原模板，旧版二进制不随安装包分发。

```bash
set -eu
sha256sum --quiet -c Tests/FWH/Release_candidate.sha256
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=2,3 LBM_GPU_MAP=2,3
python3 Tools/check_module_boundaries.py
python3 -m unittest discover -s Tests/Reviews
flags=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DLBM_DISTRIBUTION_FP32=ON
  -DHDF5_NO_FIND_PACKAGE_CONFIG_FILE=ON -DHDF5_ROOT="$HF/deps/hdf5" -DHDF5_DIR="$HF/deps/hdf5/cmake")
cmake -S . -B cpu "${flags[@]}" -DLBM_PREPROCESS_ONLY=ON -DLBM_BUILD_BENCHMARK_CASES=ON \
  -DLBM_ENABLE_TEST_HOOKS=OFF -DAMReX_DIR="$HF/unified/amcpu/lib/cmake/AMReX"
for build in prod hooks; do
  test "$build" = hooks && flag=ON || flag=OFF
  cmake -S . -B "$build" "${flags[@]}" -DLBM_PREPROCESS_ONLY=OFF -DCMAKE_CUDA_ARCHITECTURES=70 \
    -DLBM_ENABLE_TEST_HOOKS="$flag" -DAMReX_DIR="$HF/deps/amrex/lib/cmake/AMReX"
  ninja -C "$build" -j4 lbm3d
done
ninja -C cpu -j4 lbm3d_preprocess lbm3d_layout lbm3d_post
ninja -C prod -j4 lbm3d_fwh_acceptance
bash Tools/package_runtime.sh cpu prod hooks bundle
(cd bundle && sha256sum -c lbm3d-linux-x86_64.tar.gz.sha256)
mkdir unpack iso
tar xzf bundle/lbm3d-linux-x86_64.tar.gz -C unpack
root=$PWD/unpack/lbm3d
(cd "$root" && sha256sum --quiet -c SHA256SUMS)
for b in cpu prod; do cmake --install "$b" --component Runtime --prefix "$PWD/runtime"; done
t=Tests/FWH
python3 "$t/check_runtime.py" "$t/Release_candidate.sha256" cpu prod runtime audit.sha256
(cd "$root" && sha256sum --quiet -c ../../audit.sha256)
(cd iso && LBM_DELIVERY_GPU=2 bash ../Tests/Core/installed_delivery.sh "$root" --fwh)
pvpython "$t/check_preview.py" iso/work/FWH/package-fwh/Fwh/Geometry.xdmf
b=$root/bin
args=(--preprocess "$b/lbm3d_preprocess" --solver "$b/lbm3d" --post "$b/lbm3d_post")
python3 "$t/check_delivery.py" "$root" delivery.json --legacy-runtime "$LEGACY"
python3 "$t/check_versions.py" --post "$b/lbm3d_post"
python3 "$t/check_axis_budget.py" --post "$b/lbm3d_post"
python3 "$t/check_integrity.py" "${args[@]}"
python3 "$t/check_controls.py" "${args[@]}" --empty-rank --short-write
python3 "$t/check_storage.py" "$b/lbm3d_preprocess" "$b/lbm3d" --ranks 2
python3 "$t/check_restart.py" "$b/lbm3d_preprocess" "$b/lbm3d" --light --gpus 2,3 \
  --hooks "$root/verification/bin/lbm3d"
python3 "$t/check_seams.py" "${args[@]}" --trace prod/lbm3d_fwh_acceptance --output seams.json
python3 "$t/measure_output.py" "$root" out.json
python3 "$t/measure_scale.py" "$b/lbm3d_post" scale.json --repeat 1
```

原版对照用 measure_scale.py 的 --baseline 指向初包的 lbm3d_post。SDK 按[安装样例](../../Source/README.md#并行案例包)分别从 CPU、CUDA 安装前缀构建 Tests/PackageConsumer，交叉替换 AMReX_DIR 验证拒绝。独立后处理采用同一组 HDF5 参数，单独配置 Acoustics 并构建 lbm3d_post。
