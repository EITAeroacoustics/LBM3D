# exaflow

exaflow 是面向**静止物体绕流噪声**的数值声学风洞。CPU 前处理生成并行案例包，CUDA/MPI 求解器推进流场、采集固定积分面，独立 FW-H 工具计算测点声压。数值核心采用 D3Q19、三阶速度平衡态、BGK 和原地 AA。使用无量纲输入，目标 Ma < 0.3。本版不支持动网格和滑移界面。

| 任务 | 从这里开始 | 结果的适用范围 |
|---|---|---|
| 核对安装和命令 | [用户手册](Examples/README.md)与[均匀流](Examples/UniformFlow/) | 先预检，再短跑 |
| 贯通固定外形和声学流程 | [独立复跑](Docs/P0.7-independent-replay.md) · [试验工具](Tools/AcousticTunnel/README.md) · [原始记录](Tests/Reviews/tunnel_p0_20261219/README.md) | 启动段只验证流程。[P0 自动验收通过](Docs/P0.7-signoff.md)，暂不作声级或设计比较 |
| 核对 LES 与平壁 WMLES | [TGV](Examples/TGV3D/)与[通道短算](Examples/ChannelWMLES/README.md) | [长期统计的适用范围](Tests/Reviews/les_main_20261219/M3.md)仅涵盖指定工况，固定 STL 不使用平壁函数 |

[支持清单](Docs/LBM-support.md) · [项目目标](项目目标.md) · [实施任务](LBM3D实施任务.md) · [风洞验收协议](Docs/P0-static-acoustic-tunnel.md) · [LES 集成审查](Tests/Reviews/les_main_20261219/M5.md) · [五轮维护审查](Tests/Reviews/quality_20261219.md) · [历史核心基线](BASELINE.md)

固定浸入边界统一采用 [AMReX EB2 重建几何](LBM3D实施任务.md#p2-ibm-eb2)。CPU 前处理已从二进制 STL 生成 V23 几何及 D3Q19 反射计划，支持分布式回读和审计。CUDA 求解器按当前分区加载 V23，在最细层执行 AA 反射修正并统计力和力矩。旧固定边界包须重新前处理。见[几何回读](Tests/Preprocess/eb_package_20261212.md)和[GPU 短程验证](Tests/IBM/eb_gpu_20261212.md)。使用含 EB2 顶点的新包可输出并行表面密度。见[可视化与历史物理验证记录](Tests/IBM/eb_delivery_20261212.md)。

开发与定版按[关联回归清单](Tools/regression_selection.md)选择测试。球体算例最高 D96，日常回归优先小球或 D48。

[Re=250 球体稳定性试验](Benchmarks/RefinedSphere3D/eb2_re250_stability_20261212/README.md)记录了无缓冲时的载荷振荡、双端缓冲设置和 D48／D96 网格复核。

产品名统一写作 **exaflow**。**LBM3D** 表示三维格子玻尔兹曼方法及其数值核心。开发者继续使用 `LBM3D::solver` 与 `lbm3d::LBM3D`。配置仅接受六面边界与具名探针组。案例包使用 V23，精确续算仅接受 HDF5 V2 断点。

## 从配置文件运行

已部署的用户请从[使用手册](Examples/README.md)和[均匀流模板](Examples/UniformFlow/)开始。两个程序均支持 `--check-config 文件` 预检与 `--config 文件` 正式运行。[参数说明](Examples/InputNames.md)列出必填项、单位、默认值和边界约束。启用 `LBM_BUILD_BENCHMARK_CASES` 的 CPU 安装还包含 [TGV3D](Examples/TGV3D/)、[SquareDuct](Examples/SquareDuct/)、[固定 STL](Examples/FixedSTL/)、[非凸体](Examples/NonconvexSTL/)、[局部分层 TGV](Examples/RefinedTGV/) 和[分层球体](Examples/RefinedSphere3D/)。[T16](Examples/SquareDuctScaling/) 使用单独的验证组件。安装时生产模板与手册位于 `share/exaflow/`。打包者可在 Linux 上从同一源码的三个构建目录执行 `bash Tools/package_runtime.sh build-cpu build-gpu build-hooks 新目录 [T16结果根目录]`，生成含校验清单的压缩包。可选的结果根目录应含 scale128、scale256、scale512 三档。

单层均匀流使用[逐面边界](Examples/InputNames.md#六面边界)，支持周期、对称、静止无滑移壁面、完全滑移壁面、速度入口、密度出口和远场。修改[各面参数](Examples/README.md#六面边界和分组探针)后需重新前处理。请配套更新前处理与求解程序以读写 V23。

部署人员可将两套独立构建的运行组件安装到同一发布目录。以下示例使用已编译的 CPU 和 CUDA 生产构建，测试钩子关闭。

```sh
cmake --install build-preprocess-cpu --component Runtime --prefix "$PWD/runtime"
cmake --install build-solver --component Runtime --prefix "$PWD/runtime"
```

[Linux 打包脚本](Tools/package_runtime.sh)生成 `exaflow-linux-x86_64.tar.gz`，解压后进入 `exaflow/`。使用新建的构建目录和安装前缀。主程序目标与命令同名，不生成旧命令链接。作业脚本按[升级说明](Examples/README.md)更新。

生产安装包和计时验证组件中的命令只读取 `--config FILE` 或 `--check-config FILE`。直接传入文件名或追加 AMReX 参数会被拒绝。底层回归的输入约定见[开发测试入口](Tools/regression_selection.md#开发测试入口)。

普通案例只调用 `exaflow_preprocess` 和 `exaflow`。启用基准案例时还安装离线布局工具 `lbm3d_layout`，供[历史球体研究](Benchmarks/RefinedSphere3D/README.md)使用。需在目标机配置匹配的 CUDA、MPI、OpenMP 和动态库环境。完整开发库仍分别安装到独立目录。

开发者可查阅[参数映射](Examples/InputMapping.md)。下文基准脚本和专用案例仍使用 AMReX 原生输入。

[安装后验证](Examples/README.md#安装后验证)使用Python 3.10+、NumPy、h5py 和预编译组件，覆盖 TGV、方管、小球和 T16。生产计算仍只需配置和数据文件。

## 已有验证记录与适用范围

下表记录各次测试的构建与适用范围。二阶平衡态的 TGV 结果不能直接用于三阶构建。层间算子、案例包或模型变更后须核对相应判据。历史性能数据仅适用于当时的测试条件。

| 目标 | 已完成的验收与适用范围 |
| --- | --- |
| TGV 数值精度 | 二阶平衡态构建以 FP64 运算、FP32 静止平衡态偏差存储，在 Re=1600 全周期 TGV 的 128³／256³／512³ 计算中通过项目设定的公开谱方法 DNS 标量误差判据；该结论只适用于记录中的版本与工况。[DNS 验收记录](Benchmarks/TGV3D/dns_re1600_mixed_20261130.json) |
| 壁面与均匀体积力 | 三阶平衡态生产构建通过 Strack–Cook 方管 16／32／64 横向网格的解析剖面检查，32 档有 1／2／4 卡一致性记录。[T14 记录](Benchmarks/SquareDuct/validation_20261213.json) |
| AA 多卡正确性 | 128³ TGV 在第 10／11 步的有效区 19 个存储分量于 1／2／4 卡间逐字节一致；核心运行控制、长程稳定性和 CUDA 内存检查也已通过各自的专项门槛。[核心交付核查](Tests/core_validation_20261201.json) |
| 固定四层局部加密 | V23 案例包保存 0～3 级、逐级 2:1 的嵌套区域与初始宏观场。二阶平衡态构建的全周期、零体积力 TGV 四层 64³ 补丁对全细 512³ 参考，在相同物理时刻的全域密度 RMS 为 `8.0e-6～9.7e-6`，约占初态密度扰动的 5%～6%；复合守恒与有效分布函数正性通过，0／1／2／10 粗步的 1／2／4 卡整场存储逐字节一致。16³ 补丁的 TGV 密度精度未通过，不能将此结论外推至任意分辨率。[加密验收说明](Benchmarks/Refinement/README.md) |
| 分层 Surfel 联合数值路径 | V23 在稀疏层级的最细层使用 EB2 反射输运。T34 和 T61 检查 0／1／2／10 粗步 × 1／2／4 rank 的有效区 19 分量逐字节一致与末态正性，T71 检查非凸多次反射和载荷。这是短程数据流门槛，尚不构成 Re=250／100／300 球体物理验收。[联合契约](Benchmarks/RefinedSphere3D/README.md) |
| 单卡容量 | 2026-11-30 在 V100 32 GB、`amrex.the_arena_init_size=0` 下，`max_grid_size=64` 通过 720³，`max_grid_size=128` 通过 744³；各包含 10 步试算和 100 步持续运行。容量数值对应记录中的版本、设备与配置。[容量记录](Benchmarks/TGV3D/capacity_limits_20261130.json) |
| 多卡扩展 | [单机四卡 UCX 性能基线](Tests/Reviews/exaflow_core_20261215/README.md)使用 1／2／4 张 V100，128 档效率仅作参考，256／512 档用于性能对照。512 强扩展全域为 `512×1024×512`，弱扩展每卡 `512³`。见[方管测试方法](Benchmarks/SquareDuctScaling/README.md)。 |
| 核心与案例包复用 | CUDA 安装包提供[独立单层内核](Source/CoreExtensions.md#单层推进接口) `LBM3D::kernel`、单层驱动 `LBM3D::solver`、固定层级 `LBM3D::hierarchy` 和 `LBM3D::caseio`；CPU 前处理安装包提供读写目标。源码树外案例已分别构建运行。[核心交付核查](Tests/core_validation_20261201.json)、[CaseIO 复用回归](Tests/review_fixes_validation_20261203.json) |

## 当前程序能力

- CPU 的 MPI/OpenMP 构建生成 `exaflow_preprocess`，CUDA/MPI 构建生成 `exaflow`。前处理程序根据案例并行写出四分量 FP64 初始宏观场及网格、边界和均匀体积力设置；案例包不保存前处理 rank 归属，求解器由 AMReX 按本次 MPI 进程数分配网格块并分布式读取。当前内置均匀场，启用基准案例后还提供全周期 TGV、方管和扰动通道；`sphere_static` 从闭合单体 STL 读取几何，生成最细层 EB2 反射计划，支持可选的初始均匀速度及局域尾流扰动。球体物理验收未完成。
- 数值核心以一份 19 分量分布函数场和一层 ghost 推进。默认将 `g_q=f_q-w_q` 存为 FP32，宏观量、平衡态及碰撞运算使用 FP64；不常驻整场密度和速度。编译选项 `LBM_DISTRIBUTION_FP32=OFF` 只用于历史复现或专项调查。
- 支持周期面、静止无滑移壁面、理想滑移／对称面及其组合，并可施加恒定均匀体积力；单层和固定分层球体案例的对称面可与速度入口／密度出口组合。非海绵格点的体积力使用 Guo 力项与半步速度修正；海绵强度为正的格点按确定路线跳过 Guo 力。`HaloExchange` 只交换界面所需方向的存储值，MPI 数据经主机缓冲区暂存。
- 固定局部加密按层分布式读取四分量初态，递归执行每级两个子步，以守恒体积拆分／合并耦合粗细界面。无固定边界的分层包用于全周期、零体积力、无 Surfel 的静态嵌套区域；V23 在稀疏矩形块层级的最细层放置固定 EB2 边界，支持 y/z 镜面对称面或开放远场，可在开放面设置 L0 稀疏缓冲层。相邻层固定 2:1，每个子区距父区边缘至少两父格；Surfel 支撑格须留在最细层内部，开边界缓冲只作用于 L0 且与首个细层 patch 隔开。补丁没有统一的物理最小厚度，须按界面位置和载荷收敛选择。
- `SingleLevelDriver` 和 `FixedHierarchyDriver` 分别管理单层和固定层级求解，共用初始化、推进和停止控制约定。求解器程序按需输出标量指标、紧凑字段摘要或宏观场截面；固定步窗计时和逐字节状态流仅在验证构建中启用。

可从宏观初场或[精确断点](Source/README.md#并行-hdf5-断点)启动。Parallel HDF5 提供案例包、断点及[截面、表面和体场时间序列](Source/README.md#hf14-科学场时间序列)。默认使用 `laminar` 和 `resolved`。可选 [Smagorinsky LES](Source/TurbulencePlan.md) 和 [Spalding 平壁 WMLES](Examples/ChannelWMLES/README.md)。[限定签收](Tests/Reviews/les_main_20261219/M3.md)覆盖单层光滑静止平壁 H48/L7 和 H35/L4 双初态。固定 STL 保留普通 EB2 反射、载荷与 [FW-H 固壁采样](Source/SurfaceSampling.md)，不提供曲面壁面函数。球体和开放边界的物理验收尚未完成。多节点能力、VLES 和运动边界见[后续任务](LBM3D实施任务.md)。

## 构建、案例与开发

[架构职责与命名](Source/CoreExtensions.md#架构职责与命名)说明从用户配置到计算和输出的调用关系。外部 C++ 调用方见[单层推进接口](Source/CoreExtensions.md#单层推进接口)。

CUDA 版 AMReX 未启用 EB 时，配置求解器前请设置 `AMREX_EB2_INCLUDE_DIR` 指向同版本 CPU 安装的 `include` 或源码的 `Src/EB` 目录，也可在 CMake 配置时指定 `-DLBM_EB2_INCLUDE_DIR=路径`。固定包络切分只使用几何模板头文件，无需链接 CPU 库。

从 [GitHub 仓库](https://github.com/EITAeroacoustics/LBM3D) 获取源码。前处理需要三维 MPI/OpenMP/双精度 AMReX；求解器需要独立的三维 CUDA/MPI/双精度 AMReX。前处理的职责、构建和案例包生成见[前处理说明](Source/Preprocess/README.md)，求解器模块与运行接口见[求解器说明](Source/README.md)。TGV 的输入和测试见[TGV 案例](Benchmarks/TGV3D/README.md)与[测试说明](Benchmarks/TGV3D/TESTS.md)；方管的解析对照和并行扩展分别见[方管案例](Benchmarks/SquareDuct/README.md)与[扩展测试](Benchmarks/SquareDuctScaling/README.md)。冻结的 P1 FP64 对照保存在 [reference_p1_fp64.json](Benchmarks/TGV3D/reference_p1_fp64.json)。

开发者首次启用提交前风格检查时运行 `python3 -m pip install pre-commit==4.3.0` 和 `python3 -m pre_commit install`。PR 自动检查改动代码风格及 CPU 单元测试；命名和提交前审查规则见 [AGENTS.md](AGENTS.md)。CUDA/MPI 数值门槛在 GPU 工作站执行。
