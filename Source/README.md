# LBM3D 求解器

求解器构建要求三维 CUDA、MPI、双精度 AMReX；TGV 已通过单层物理精度验收，方管案例用于体积力与壁面的解析剖面验证。问题无关的数值核心固定采用 D3Q19、二阶平衡态、BGK 和原地 Alternating Access（AA），支持均匀体积力以及静止无滑移壁面与周期面的组合。固定 2:1 局部加密的 V10 路径用于全周期无 Surfel 场，V11 支持最细层 Surfel 和 x 向入口／出口，V12 增加稀疏、非矩形层级，V13 增加固定凸体的反射目标输运候选；球体物理尚未验收。求解器通过 AMReX 的 `ParallelFor`、`amrex::Gpu` 和 `MultiFab` 接口执行 GPU 计算与数据管理。

## 模块与数据流

| 模块 | 职责 |
| --- | --- |
| `Solver/Driver.*` | 单层或固定多层初始化、递归子步、停止条件和间隔步数进度日志 |
| `Solver/SolverInput.*` | 求解器程序的输入适配：从运行输入读取黏度与停止条件，不编入核心库 |
| `Solver/SolverParameters.H` | 核心与 Driver 接收的运行参数值类型；独立案例可直接构造 |
| `Solver/run.cpp`、`Solver/RunRefinedPackage.*`、`Solver/RunDiagnostics.*`、`CompositeMetrics.*`、`StateMetrics.*`、`StateSummary.*`、`StateStream.*`、`SamplePlane.*` | 读取案例包、选择本次运行映射、调用 Driver 并按需输出单层或复合诊断 |
| `Preprocess/preprocess.cpp`、`UniformCase.*`、`InitialMacroWriter.H`、`PreprocessCase.H` | 选择案例、生成四分量初始宏观场并组织案例包写出 |
| `Preprocess/PreprocessGrid.*` | 构造 AMReX 基础网格，读取稀疏布局或配置矩形加密层级并分配网格块 |
| `Preprocess/SurfelTolerances.H`、`SurfelGeometry.*`、`SurfelGeneration.*`、`SurfelPlan.*`、`SurfelFluidCells.*`、`SurfelPackageWriter.*`、`ReflectedTransportWriter.*`、`ReflectedMoments.*` | 集中定义 Surfel 几何容差及 FP64 舍入护栏；按本 rank 拥有的网格块裁剪三角面，生成方向性扫掠交叠和凸体流体格体积／质心；V13 以 8 块为几何计算批次、最多累计 32 块后交换反射片段，OpenMP 并行几何和矩计算；受固体影响的流体格只路由到相邻块所属的 rank，随后生成源列、目标行与梯度重构计划。非凸闭合曲面的单体素体积矩仍为独立 CPU 原型 |
| `Case/CaseData.H` | 前处理、案例包和求解器共用的边界、体积力和宏观状态值类型 |
| `CaseIO/CasePackage.*`、`SurfelPackage.*`、`ReflectedTransportPackage.*` | 案例包格式、初始宏观场、静态 Surfel 与 V13 反射输运计划的分布式读写，以及包内几何和推荐映射的解释 |
| `LBM3D/LBM3D.*`、`LBM3D/InitializeState.cpp` | 物理参数、网格和状态分配、案例初始化调用 |
| `LBM3D/D3Q19.H`、`Equilibrium.H`、`Moments.H` | 固定速度集、平衡态和格点宏观量 |
| `LBM3D/PhysicalPopulations.H`、`PopulationStepCorrection.H` | 只读物理分布函数访问、按需宏观量计算及问题无关的单步接口修正点 |
| `LBM3D/BodyForce.H` | 半步动量修正和 Guo 力项 |
| `LBM3D/AdvanceAA.cpp` | AA 奇偶步碰撞与流移；体积力非零时在 BGK 碰撞中加入 Guo 力项 |
| `LBM3D/HaloExchange.cpp`、`Internal/HaloExchange.H` | 内部通信计划、一层紧凑界面交换与奇步反向散布 |
| `LBM3D/WallBoundary.cpp`、`Internal/WallBoundary.H` | 物理壁面链接计划、AA 奇偶步的静止无滑移回弹 |
| `LBM3D/CaseDefinition.H` | 求解器直接初始化接口，组合初始条件、边界和均匀体积力 |
| `LBM3D/GridLayout.H` | 可选的案例网格块与本次运行的块到 rank 映射；几何与网格配置显式传给核心 |
| `LBM3D/InitialStateWriter.H` | 将给定宏观状态或案例包初态转换为 D3Q19 平衡分布函数 |
| `Refinement/CoarseFineBoundary.*`、`VolumetricTransfer.H` | 固定 2:1 层间 AA 路由、逐方向守恒体积拆分／合并和界面面积级暂存；奇步限制回粗层采用一次批量跨 rank 拷贝 |
| `Benchmarks/TGV3D/` | TGV 初始场定义、输入与调用生产程序的回归脚本 |
| `Benchmarks/SquareDuct/` | 方管初始场定义、输入与解析剖面测试脚本 |
| `Benchmarks/SquareDuctScaling/` | 复用方管定义，只测试 y 向强弱并行扩展效率 |
| `Benchmarks/Refinement/` | 两层与四层的界面、全细参考、1／2／4 卡位级及容量／纯推进验收 |
| `Benchmarks/RefinedSphere3D/` | V11／V12／V13 固定最细层 Surfel、x-open/y,z 周期的多卡数值门槛、Re=250 载荷与近壁诊断；V13 D48 四层和 D96 五层候选的网格、界面敏感性检查 |
| `IBM/SurfelCorrection.*`、`ReflectedTransportCorrection.*`、`ReflectedPopulationGpu.*` 等 | 固定无滑移 Surfel 的稀疏采样、速度差散布或 V13 反射目标输运、跨 rank 路由、AA 槽写回及体积加权质量诊断；可挂接于单层或固定层级的最细层，数值模型尚未物理验收；`ibm.load_interval` 按需输出流体对物体力和力矩 |
| `Benchmarks/Sphere3D/` | 球面三角剖分、V6/V7/V8 案例包及 1／2／4 卡球体与入口／出口试算验证 |

前处理程序从均匀场、TGV、方管或球体静止场的 `PreprocessCase` 定义生成四分量初始宏观场，将边界、均匀体积力和网格写入案例包；它不读取黏度或运行停止条件，也不链接 `lbm3d_solver`。求解器程序读取案例包元数据，根据本次 rank 与硬件选择映射，再从运行输入读取 `physics.nu`、停止条件与进度间隔并交给 `Driver`。`Driver` 不解析输入，只将黏度传给 `LBM3D` 并管理运行控制。前处理的 `InitialMacroWriter` 只写密度和速度；分层包每层用 `VisMF` 写完宏观初态即释放该层 `MultiFab`，Surfel 几何仅依赖网格块与 rank 映射。包启动时求解器程序读取 `InitialMacros`，由核心 `InitialStateWriter` 转换为分布函数。独立案例仍可通过求解器 `CaseDefinition` 的回调直接初始化。`boundary.lo/hi` 逐面选择 `Periodic`、`NoSlipWall`，或 x-low `VelocityInlet` 与 x-high `PressureOutlet`，`uniform_body_force` 给出恒定三维力密度。每个轴的周期面须成对，且与 `geometry.is_periodic` 一致。力密度乘以单步 `dt` 得到动量冲量；Guo 力项、半步速度修正和平衡态生成均在求解器核心中。Halo 只通过主机暂存缓冲区与 MPI 交换数据。`LBM3D` 内部使用 `AmrMesh` 管理网格，不对案例开放其网格修改接口；案例通过 `DomainGeometry()` 读取单层几何。`lbm3d_solver` 公开案例所需的求解器头文件，通信实现头文件仅供库内部编译；TGV、方管和球体的 `PreprocessCase.cpp` 只编入前处理程序。新案例可在自己的目录构造 `CaseDefinition` 并链接 `lbm3d_solver`，无需修改核心。

前处理采用 MPI 分配网格块，并以 OpenMP 并行生成初始场、Surfel 几何和反射体积矩；各 rank 分布式写入案例包。前处理只支持 CPU/OpenMP AMReX，不链接求解器，也不解释 AA 存储。CPU 与 CUDA 求解器使用相同的案例包格式。历史 MPI+GPU 对照保存在[后端测试记录](../Benchmarks/RefinedSphere3D/v13_preprocess_supported_backends_20261206.json)；当前路线已确定为 MPI+OpenMP，跨节点共享文件系统和更大几何的扩展验收仍待完成。

当前 `PreprocessCase::surface_triangles` 在每个 rank 生成完整的闭合三角网；闭合性校验和凸体流体体积矩也使用完整几何。因此几何内存仍随每 rank 的完整面片数增长，现阶段不能把静态 Surfel 前处理称为分布式几何读取。先前试验过按块筛选候选面片，虽保持数值结果，但没有可确认的完整前处理提速，已撤回，见[试验记录](../Benchmarks/RefinedSphere3D/v13_preprocess_surface_box_index_trial_20261206.json)。后续若接入大型外部网格，须同时设计分布式闭合性校验和保持凸体体积矩正确的几何查询，不能仅按网格块裁掉其余面片。

V13 前处理按 D3Q19 方向生成静态反射输运几何计划，并检查目标格及其流移前驱格处于最细有效区；本 rank 的源片段和目标行直接归入本地容器，仅跨 rank 记录使用 MPI 字节流。目标行审计的目标、前驱查询和回复缓冲按阶段释放，避免三轮通信数据同时留在主机内存，见[内存对照](../Benchmarks/RefinedSphere3D/v13_preprocess_audit_memory_20261206.json)。源块计划按八块一批组装、写盘并释放，仅保留紧凑的审计记录；[配对测试](../Benchmarks/RefinedSphere3D/v13_preprocess_stream_boxes_20261206.json)中 D192 的四 rank 主机最大常驻内存从 2,548,300 降至 2,286,960 KiB，完整耗时为 84.60／85.37 秒，362 个包文件逐字节相同。它不解释 AA 奇偶槽位。运行时的槽位映射、碰撞后分布函数采样和单步写回属于 `IBM/` 与求解器。`Tests/IBM/ReflectedTargetReference.*` 与 `ReflectedPopulationReference.*` 分别是测试专用的 CPU 几何和单步参考实现，不编入前处理或求解器生产程序。

反射目标体积与完整扫掠支撑使用同一个相对几何零阈值 `64 ε² V_cell`。在 D48 的 sub6 球面上，原 CPU／GPU 包相差 12 条最大体积 `6.38×10⁻⁴¹` 的目标路由；统一阈值后两端记录身份一致，T33／T34 门槛通过，见[目标零体积对照](../Benchmarks/RefinedSphere3D/v13_preprocess_sub6_target_zero_20261206.json)。该阈值随格体积缩放，不编码特定球面坐标或分辨率。

中间层流体记录按八块生成、过滤并释放临时场；审计记录在形成源与目标键后释放，再进行跨 rank 行检查。[内存生命周期复测](../Benchmarks/RefinedSphere3D/v13_preprocess_memory_lifetime_20261206.json)记录了 D48 和 D192 的完整耗时、常驻内存及案例包逐字节对照；单次测量仅用于确认无明显回退，不作为稳定加速比。把最终 Surfel 块也改为逐批写盘的试验未降低 D192 的后续反射输运峰值，完整耗时从约 76.7 增到 82.1 秒，已撤回。

V13 源片段合并在分组后释放输入数组，并在生成各源记录后移除对应分组，避免输入、全部分组和增长中的输出同时占用主机内存。[D192 配对记录](../Benchmarks/RefinedSphere3D/v13_preprocess_merge_release_20261206.json)中四 rank 最大常驻内存由约 2,320,000 降至 2,252,996 KiB，362 个包文件逐字节相同；完整耗时约 85 秒，单次差异不足以证明提速。

每批生产者片段转交给源块后立即释放已搬走的本地容器与已复制的跨 rank 字节缓冲。[D48／D192 配对记录](../Benchmarks/RefinedSphere3D/v13_preprocess_batch_buffer_release_20261206.json)显示单节点四 rank 的进程最大常驻内存分别降低约 19／15 MB，案例包逐字节相同。当前实现仍将全部本地源片段保留到组装阶段，故这项释放只缩短批次暂存的生命周期，尚未使反射输运的总内存随块数有界。

分层案例包写入完成时输出一行 `PREPROCESS package rank-max seconds`，分别统计四分量初态生成与 `VisMF` 写入、Surfel 几何与检查、Surfel 文件写入及同步、反射输运。每项是各 rank 在全部层上的累计时间再取最大值，最大值可能来自不同 rank，不能相加当作完整壁钟耗时。[D48／D192 阶段记录](../Benchmarks/RefinedSphere3D/v13_preprocess_stage_timing_20261206.json)确认加入计时前后案例包逐字节相同；D192 的反射输运和 Surfel 写入是当前值得继续评估的阶段。

前处理对本 rank 所属的 Surfel 网格块并行写文件，默认每 rank 最多使用 4 个主机线程。`package.surfel_write_threads` 可设为 1 到本 rank 可用的几何工作线程数；设为 1 时顺序写入。这个参数只改变写盘调度，不进入案例包，也不改变块到 rank 映射；外部程序直接调用案例包库时默认顺序写入。共享文件系统上的线程数应以 `surfel_write` 阶段和完整前处理时间共同衡量。[单节点 1／2／4／8 线程试验](../Benchmarks/RefinedSphere3D/v13_preprocess_parallel_surfel_write_20261206.json)记录了目前的收益及适用范围。

四分量初态通过 AMReX `VisMF` 并行写入。前处理可用 `package.vismf_noutfiles` 设置每层最多同时使用的数据文件数，必须为正数，实际值由 AMReX 限制在 MPI rank 数以内；未设置时沿用当前 AMReX 的默认值。前处理会打印实际值。该参数仅控制写盘文件并发，不写入案例包，也不改变求解器的读取映射；共享文件系统上应结合实际吞吐和元数据压力选择。

Surfel 文件使用 64 KiB 主机缓冲和 `to_chars` 写入原有十进制文本格式。[同输入对照](../Benchmarks/RefinedSphere3D/v13_preprocess_surfel_text_writer_20261206.json)中，四 rank 的细球面 D48 两组完整运行分别由 85.33／85.79 秒降至 78.78／76.77 秒，各组 1,532 个包文件逐字节相同；最终源码复测为 76.37 秒。D192 的 Surfel 写入阶段缩短，但未测得完整运行提速。文件数仍随网格块数增长，跨节点共享文件系统吞吐尚未验收。

V13 反射输运文件复用同一 64 KiB 十进制写入器，维持文件格式和先写临时文件再改名的完成语义。[D192 单组配对记录](../Benchmarks/RefinedSphere3D/v13_preprocess_transport_text_writer_20261206.json)中，四 rank 的写入阶段由 14.43 秒降至 3.92 秒，完整前处理由 66.52 秒降至 58.97 秒；两份 362 文件、约 5.60 GB 的案例包逐字节相同。该单组数据不代表稳定的端到端加速比，跨节点共享文件系统表现仍需验收。

[并行写盘后的历史后端对照](../Benchmarks/RefinedSphere3D/v13_preprocess_backend_postwrite_20261206.json)在单节点四 rank、每 rank 四写线程下，D48 的 MPI+OpenMP／MPI+GPU 完整耗时为 8.98／10.53 秒；D192 两组反序配对分别为 76.22／78.50 和 76.20／78.08 秒。两端包的记录身份和顺序一致，浮点矩满足格尺度容差。该数据用于解释已确定的 MPI+OpenMP 前处理选型；多节点共享文件系统与超大规模内存仍需验收。

MPI+OpenMP 前处理使用单独的构建目录和三维 MPI/OpenMP/DOUBLE AMReX：

```sh
cmake -S . -B build-preprocess-cpu -DCMAKE_BUILD_TYPE=Release \
  -DAMReX_DIR=/path/to/cpu-amrex/lib/cmake/AMReX -DLBM_PREPROCESS_ONLY=ON
cmake --build build-preprocess-cpu --target lbm3d_preprocess -j
```

该构建只输出前处理程序。运行时按每个 rank 获得的物理核心数设置 `OMP_NUM_THREADS` 并绑定线程；各 rank 独立生成和写入自己拥有的网格块。CUDA/MPI 求解器在另一个构建目录编译。

MPI+OpenMP 构建可单独安装 `lbm3d_preprocess`、`LBM3D::caseio` 及前处理公共头文件，供外部案例项目链接；该安装包不提供 `LBM3D::solver`。CPU 前处理与 CUDA 求解器使用不同的 AMReX 构建，应安装到不同前缀，并在外部项目配置时分别指定匹配的 `LBM3D_DIR` 与 `AMReX_DIR`。[安装包验证](../Tests/PackageConsumer/preprocess_cpu_package_20261206.json)覆盖外部案例的双 rank 写入／读取、CUDA 包原有消费者和后端不匹配时的明确拒绝。

[正式源码树的双后端对照](../Benchmarks/RefinedSphere3D/v13_preprocess_supported_backends_20261206.json)在同一工作站、四 rank、每 rank 七个物理核心下记录了逐 rank 内存。D48 完整前处理为 OpenMP 9.04 秒、CUDA 10.51 秒；D192 两组反序配对分别为 76.70／76.50 秒和 76.83／77.10 秒，端到端近乎持平。D192 CPU 进程峰值约 1.42～1.61 GiB／rank，GPU 进程约 1.93～1.99 GiB／rank，第二组 GPU 运行另采样到每卡约 1.14 GiB 设备内存。D192 两 rank 补测在每 rank 绑定十四个物理核心后，OpenMP／CUDA 用时 133.22／136.56 秒，进程峰值分别为 2.44～2.63／2.88～2.95 GiB／rank。D192 单 rank OpenMP 用时 253.72 秒、峰值 4.83 GiB；该包经 GPU 版 1／2／4 rank 分布式读取，五层宏观初态哈希一致。两端非反射文件逐字节相同，反射记录的身份和顺序相同、矩差在格尺度容差内；这组数据不证明多节点共享文件系统上的最优后端。

应用共享缓冲写入器后的[同源码后端补测](../Benchmarks/RefinedSphere3D/v13_preprocess_transport_text_writer_20261206.json)按 CPU／GPU／CPU 顺序运行 D192，完整时间分别为 58.97／64.00／57.25 秒，最高进程常驻内存分别约为 1.52／1.98／1.49 GiB 每 rank；GPU 运行中每卡采样约 1.17 GiB 设备内存。当前前处理已固定采用 MPI+OpenMP；该 GPU 数据保留作历史选型依据。多节点、共享文件系统与更大网格的端到端扩展仍待验证。

历史 CUDA 前处理的主机几何线程在 Linux 上还受本 rank 的 CPU affinity 约束。此前四 rank 各绑定七个 CPU 时，节点级 `hardware_concurrency()` 估出的每 rank 工作线程数为十四；[同输入补测](../Benchmarks/RefinedSphere3D/v13_preprocess_affinity_20261206.json)在限制为七个后完整时间为 63.53 秒，原值为 64.00 秒，单次差异不足以证明提速。该约束保证预处理遵守 MPI 启动器分配的 CPU 资源。

[案例包文件统计](../Benchmarks/RefinedSphere3D/v13_preprocess_file_layout_20261206.json)显示，D48 的 934 个 Surfel 文件中有 498 个空记录文件，576 个反射输运文件中有 298 个；D192 对应为 271 个中的 215 个、64 个中的 8 个。这些文件占用字节很少，但跨节点共享文件系统的元数据开销尚未测量。直接省略空文件会使合法空块与丢失文件无法区分，需要另设版本化索引；当前保持 V13/V14 包格式。

同一 D192 案例的单节点 OpenMP 补测中，4 rank × 7 线程用时 77.06 秒、每 rank 峰值最高 1.57 GiB；8 rank × 3 线程用时 50.01 秒、最高 0.87 GiB。各 rank 独立峰值之和由 6.16 增至 6.78 GiB，包文件数由 362 增至 382。两份案例包的 337 个非 `InitialMacros` 文件逐字节相同，GPU 读取后的五层初态哈希及 Surfel 计数一致。写入 rank 数改变了 `VisMF` 文件布局，因此文件字节数不同；这组单次结果只支持在当前案例上优先试较多 MPI rank、较少线程的 OpenMP 配置，仍需多节点和更大几何规模验收。

再把 D192 分成 16 rank × 1 线程，每 rank 峰值降到 0.50 GiB，但完整耗时升至 65.15 秒；配对的 8 rank × 3 线程为 49.55 秒。两份包的静态文件逐字节相同，16 rank 包通过 GPU 端初态与 Surfel 读取合同。该工作站上 8 rank 的时间更短，16 rank 适合优先压低单进程内存的情形；两种设置占用的物理核心数也不同，不能据此推算跨节点扩展效率。

[最密内置球面 sub7 对照](../Benchmarks/RefinedSphere3D/v13_preprocess_supported_backends_20261206.json)使用 D48 四层网格和 131,072 个三角面：四 rank 的 OpenMP／CUDA 完整前处理为 83.19／85.25 秒，每 rank 峰值主机 RSS 最高 0.91／1.46 GiB；两端输运记录身份一致。CPU 改为 8 rank × 3 线程后为 77.49 秒、每 rank 最高 0.53 GiB，静态文件及分布式读取后的初态一致。此档 Surfel 几何和文件写入占主要时间，增加 rank 的单机收益较小；这些单次结果仍不替代跨节点测量。

[CPU 高密球面逐 rank 记录](../Benchmarks/RefinedSphere3D/v13_preprocess_sub7_cpu_profile_20261206.json)在四 rank × 三线程、V12 无反射输运输入下测得约 65.8 秒完整壁钟，四个 rank 的用户态 CPU 时间为 81.8～84.2 秒。各 rank 工作量相近；跳过球面包围盒之外网格块的候选改动未测得完整运行收益，已撤回。`surfel_write` 阶段计时包含同步等待，不能单独解释为文件系统耗时。

当前前处理固定采用 MPI+OpenMP。历史单节点比较未测得 CUDA 前处理的端到端优势；CPU 路线逐 rank 主机内存较低，不占用求解 GPU。跨节点共享文件系统上的强弱扩展、峰值内存和案例包读取仍需实测。

跨节点前处理测量使用 [T59_preprocess_multinode.py](../Benchmarks/RefinedSphere3D/T59_preprocess_multinode.py)。输出目录须位于所有节点可见的共享文件系统，前处理二进制在各节点须位于相同路径；脚本把输入中的稀疏布局复制到输出目录，先用相同的 MPI 分配检查主机数量和文件可见性，再启动实际计算。`result.json` 记录完整前处理壁钟时间、各 rank 的壁钟／用户态／系统态 CPU 时间与峰值 RSS、同节点各 rank 峰值 RSS 之和、主机名、包大小和阶段计时。该和是本作业 rank 进程 RSS 的保守上界，不含文件系统页缓存和其他进程；各 rank 峰值也不一定同时发生。预检时间不计入壁钟时间。例如在已分配至少两个、每节点有 28 个物理核心的 Open MPI 作业中：

```sh
python3 Benchmarks/RefinedSphere3D/T59_preprocess_multinode.py \
  /shared/bin/lbm3d_preprocess /shared/cases/sphere/inputs \
  /shared/results/preprocess_d192_2nodes \
  --ranks 8 --threads-per-rank 7 --min-hosts 2 \
  --mpirun-args='--map-by ppr:4:node:PE=7 --bind-to core'
```

T59 只记录前处理资源和完成包；`--threads-per-rank` 设置 OpenMP 线程数。跨 rank 的包读取、V13 记录及求解器逐位检查仍使用各自的合同测试。当前工作站只有一个节点，尚未执行上述两节点验收。

[当前 CPU 构建的 rank／线程对照](../Benchmarks/RefinedSphere3D/v13_preprocess_rank_thread_sweep_20261206.json)在单节点 D192 五层包上测得 4 rank ×7 线程约 56.2 秒、8 rank ×3 线程约 39.6 秒。八 rank 的单进程峰值内存较低，同节点各进程峰值之和较高；两种分区的 Surfel 与反射输运文件逐字节相同，GPU 求解器的四 rank 分布式读取合同一致。前处理 rank 数可独立于求解器 GPU 数选择，按目标节点的核心、内存和共享文件系统实测设置。

`Driver::Run()` 启动单层初始化并控制步数、物理时间和壁钟时间；`RefinedDriver::Run()` 对固定层级使用同一运行控制，在一个父步内递归推进每个子层两步。一个 Driver 只运行一次，独立重算需创建新实例。`LBM3D::AdvanceOneStep()` 只推进一步，且须在初始化完成后调用；AA 奇偶步实现是求解器私有步骤。每个 `LBM3D` 实例只管理本层 AMReX level 0 的分布函数，固定层级由 `RefinedDriver` 组合。求解器的初始化回调须通过 `InitialStateWriter` 恰好填充一次：独立案例调用 `Fill()`，包启动时已读取的宏观场调用 `FillFromMacroField()`；两条路径均由核心生成 D3Q19 平衡态并编码存储值。普通案例不创建整场宏观量副本。包启动时，求解器入口从 `Header` 构造各层几何与网格配置，按本次映射分布式读取本 rank 的四分量宏观场；编码完成后释放该层暂存场。

求解器常驻一份 19 分量分布函数场和一层 ghost，不常驻整场密度或速度。每个格点在碰撞时计算 FP64 宏观量；质量、TGV 指标和最终摘要从分布函数按需归约。AA 偶步在本地反向存储碰撞结果并填充 ghost，奇步从邻居读取、向邻居位置散布，再把 ghost 中的新值送回拥有有效单元的进程。域外边界在 Halo 完成后处理：静止壁面偶步将出界链接的存储值复制到壁面 ghost，奇步将 ghost 中的值复制回有效单元的反向分量；入口／出口按当前 AA 奇偶步重构缺失的物理分布函数，并写入相应 ghost 或有效槽。完成步数决定物理方向解释，无第二份分布函数场。

`LBM3D::MakePhysicalPopulationReader()` 返回 GPU 可用的只读读取器：完成步数为偶数时从本格点的第 `q` 个存储分量读取，奇数时从上游邻居的反向分量读取；两者都由核心还原为 FP64 物理 `f_q`。读取器捕获当前 AA 奇偶状态，仅在下一次 `AdvanceOneStep()` 前有效；异步诊断应在推进前完成，之后重新获取读取器。它按需计算密度和物理速度；有力时速度采用半步动量修正 `u=(Σ_q c_q f_q+dt F/2)/ρ`。初始化时，核心相应地把案例给出的物理速度转换为存储分布函数的原始动量。碰撞平衡态与 Guo 力项均使用物理速度。诊断不分配宏观场。原始 `DistributionState()` 仅作为归约所需的存储容器，不能直接把其分量当成物理方向。

`HaloExchange` 在构造时使用 AMReX `getFB(IntVect(1), periodicity)` 获取分块交叠和进程归属，按 D3Q19 方向裁剪并缓存固定通信计划；每步交换只读取该计划并使用预分配缓冲。正向填充与反向散布共用 `Begin/Finish`，单卡本地拷贝也走该入口；MPI 缓冲只装需要的分布函数值。交换器从段和方向分别推导 AA 偶步、奇步的远端发送生产者及其补集，并在建计划时检查反向散布对同一有效格点、同一分布函数分量的写入目标不重叠。网格块到 MPI rank 的分配由 AMReX 决定；当存在远端交换且可用 GPU 流至少两条时，先碰撞远端生产者并打包，再将设备到主机的暂存与其余格点碰撞排入不同 GPU 流。`Finish` 发起非阻塞发送、等待接收并启动主机到设备的暂存；其余碰撞完成后才做本地拷贝和接收解包，以保持 AA 的读写顺序。计划缓存 FAB 地址，因而在其生命周期内不能重新定义对应分布函数场。AMReX 普通 `FillBoundary` 无法按该界面的实际方向裁剪分量，现保留专用交换器。当前不支持 `BL_USE_TEAM` 共享 FAB 配置，构建时会明确报错。

SquareDuctScaling 性能脚本以 `lbm3d.timing=1` 启用同步计时，只覆盖第 11～60 步的完整数值推进，不含初始化和输出。强弱扩展以单卡时间为基线，报告 2、4 卡的单步时间与效率；TGV3D 承担数值回归和单卡容量测试，不做强弱扩展。`Driver` 只控制完整单步。

## 存储精度

默认使用 `fMultiFab`，以 FP32 存储 `g_q=f_q-w_q`；`w_q` 为全局静止平衡态（ρ₀=1、u=0）的 D3Q19 权重。初始化和碰撞写回时才转换为 FP32，Halo 直接搬运 `g_q`。读取时还原为 FP64，宏观量、平衡态、碰撞和诊断归约始终使用 FP64。混合精度已通过 Re=1600 TGV 与公开 DNS 的常规标量精度检查，详见 [TGV 测试说明](../Benchmarks/TGV3D/TESTS.md)。`-DLBM_DISTRIBUTION_FP32=OFF` 保留供历史复现或专项调查。

## 构建与运行

```sh
cmake -S . -B build/lbm3d -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_PREFIX_PATH=/path/to/amrex-3d
cmake --build build/lbm3d --parallel 4
```

上述 CUDA/MPI 构建只生成求解器。运行 T15／T11／T09 或 SquareDuctScaling 前，在单独的验证构建目录设置 `-DLBM_ENABLE_TEST_HOOKS=ON`；脚本使用 CPU 前处理和 GPU 求解器两个独立构建的可执行程序，不执行编译。

## 并行案例包

`case.kind=sphere_static` 用位于域中心的八面体细分球面生成 V6 案例包，输入 `sphere.radius`，可选 `sphere.subdivisions`（默认 3）、球心坐标 `sphere.center_x/y/z`（各轴默认域中心）和初始均匀速度 `sphere.ux/uy/uz`（默认 0）。V6 保留 V4 的 `InitialMacros`、网格和物理元数据，并在 `Surfels/Box_<id>` 中按**有效网格块**保存凸球面的稀疏流体格体积／质心、定向面片和 D3Q19 扫掠交叠；写完全部块文件后才写 `Complete`。每个 rank 仅写入或读取当前拥有的块，因此包可用不同 rank 数重新映射。`T20_surfel_package.py` 在 1／2／4 rank 写入 × 1／2／4 rank 读取矩阵下检查静态记录一致。求解器已能以独立 Surfel 模块运行 V6 的固定无滑移、单层 AA 路径，现试验守恒速度差散布；`T23_surfel_aa_bits.py` 检查 24³ 周期球体 0／1／2／10 步的 1／2／4 卡整场存储逐字节一致及体积加权质量。非凸曲面的流体体积分数与多面首次命中、近壁局部精度和 Re=100／250／300 球体物理验收仍未完成。V7 已接入 x-low 远场速度特征入口、x-high 固定密度出口的 AA 边界并通过短程多卡一致性测试；出口位置敏感性与球体物理精度尚未验证。

球体前处理输入 `sphere.inlet_outlet=1` 并设置 `geometry.is_periodic=0 1 1` 时默认写 V7 包；设置正的 `sphere.sponge_width_cells` 后写 V8 包。入口远场速度取 `sphere.ux/uy/uz`，`sphere.outlet_density` 默认 1，兼作入口特征关系的参考密度。入口的瞬时法向速度允许随出射压力扰动变化，满足 `u_x+c_s(ρ/ρ₀−1)=u_∞`，其中 `c_s=1/√3`；出口瞬时密度固定为 `ρ₀`。均匀场前处理可用 `case.boundary_x=inlet_outlet`、`case.ux/uy/uz` 及 `case.outlet_rho` 验证同一边界模块。当前入口／出口组合要求零体积力。`T24_open_boundary.py` 检查这两种 V8 包的 AA 奇偶步与多卡一致性，不作为球体物理放行证据。

V8 在 V7 开边界参数之后额外保存 `sponge_width_cells`。球体前处理可设置 `sphere.sponge_width_cells`，均匀场可设置 `case.sponge_width_cells`；默认 0 表示沿用 V7 的无缓冲层路径。正宽度时，x 两端各有指定格数的二次缓冲层，在 BGK 碰撞后以最大强度 0.15 向远场平衡态松弛。球体前处理检查两端缓冲层与球面之间至少隔一格；求解器读取 Surfel 包后再次检查所有面片和支撑格都在缓冲层之外，防止 IBM 的碰撞采样与缓冲层的碰撞公式不一致。V11 将宽度按 L0 粗格数保存，仅在 L0 应用 sponge；首个细层 patch 与两端 sponge 各隔至少一个 L0 格，避免同一物理区域出现粗细层不同的松弛规则。普通周期和静止壁面案例不使用缓冲层；开边界的长程稳定性、缓冲层位置对载荷的影响及球体物理精度仍需分别验收。

V10 保存固定嵌套、逐级 2:1 的局部加密层级。`refinement.n_levels` 包含粗层，例如 4 表示 L0～L3；`refinement.level1.coarse_lo/hi` 指定 L0 上由 L1 覆盖的闭区间，下一层的坐标则属于其直接父层。每个子区距父层有效区域至少两父格。前处理按层生成并验证四分量宏观初态，使用 `VisMF` 写 `InitialMacros`、`InitialMacros_1` 等文件，全部完成后才写 `Header` 和 `Complete`。每层可独立保存推荐块映射；求解器按本次 rank／GPU 环境选择映射并分布式读取。V10 目前只用于全周期、零体积力、无 Surfel 的静态矩形子区；不支持运行中重网格化，也不把层级网格与 AMReX 内建 AMR 时间推进混用。四层 TGV 的精度与补丁尺寸关系见[加密验收说明](../Benchmarks/Refinement/README.md)。

V11 沿用逐层初态和推荐映射，在 `Header` 中记录 `surfel_level`，仅在最细层的 `Level<N>/Surfels/Box_<id>` 按块保存静态 Surfel；本次映射可与前处理映射不同。V11 支持全周期或 x-low 速度入口、x-high 固定密度出口与 y/z 周期面，要求零体积力；当前仅生成固定凸球面，不支持曲面支撑跨粗细层。前处理要求完整球面距最细 patch 边缘至少两细格，静态流体格和 AA 写回目标均在最细有效区内。GPU 工作站的 `T31_refined_sphere_bits.py` 已通过四层 0／1／2／10 粗步 × 1／2／4 rank 全层有效区 19 分量逐字节一致、复合质量和累计载荷检查，以及 V10 零 Surfel 回归；T23／T24 集成回归也通过。[联合契约](../Benchmarks/RefinedSphere3D/README.md)记录测试输入与范围。这些结果不等于 Re=250／100／300 的阻力、尾流或脱涡物理验收。

V12 允许每层由多个不重叠矩形盒组成稀疏固定区域，前处理按层写入分布式初态，并在 L0～L2 仅保存未被细层覆盖的流体体积记录；最细层保留 Surfel 支撑。`T33_sparse_sphere.py` 检查包的分布式读取、几何体积和短程求解，`T34_sparse_sphere_bits.py` 检查 0／1／2／10 粗步 × 1／2／4 rank 的全层 19 分量逐字节一致。`T35_re250_sparse.py` 与 `T36_near_wall.py` 记录 Re=250 载荷和切割格速度。[V12 长程记录](../Benchmarks/RefinedSphere3D/v12_re250_t150_long_run_20261203.json)已运行至 `t*=150`：阻力达到预定误差门槛，横向升力和迎风近壁反向速度未达到门槛，**Re=250 物理验收失败**。

V13 在 V12 稀疏层级上增加按块保存的反射目标几何输运计划。前处理按源格及 D3Q19 方向合并源支撑的体积和一阶矩，并检查反射后每个目标格／方向的入射体积；独立 IBM 模块使用碰撞后的物理分布函数及局部梯度重构，在 GPU 上生成源列贡献、载荷和 AA 目标槽值。`T33_sparse_sphere.py --reflected-transport` 生成 V13 包；T34／T35／T36 可读取 V13 包。小球开发包已经通过 0／1／2／10 粗步 × 1／2／4 rank 的整场逐位比较，详见[小球 AA 记录](../Benchmarks/RefinedSphere3D/v13_small_aa_bitwise_20261203.json)。修复层间虚拟缺口的半步时序后，D48 带载荷的 0／1／2／10 粗步 × 1／2／4 rank 整场逐位与质量账本通过；[`t*=150` 记录](../Benchmarks/RefinedSphere3D/v13_d48_reentry_fixed_t150_trial_20261204.json)的后期阻力和横向升力均接近参考，[近壁检查](../Benchmarks/RefinedSphere3D/v13_d48_reentry_fixed_t150_nearwall_20261204.json)通过。但是[外层界面 A／B 对照](../Benchmarks/RefinedSphere3D/v13_d48_outer_interface_ab_reentry_fixed_t150_20261204.json)中横向升力变化 +8.88%，超过 3% 敏感性门槛。D96 五层 L4 球壳已完成包、目标行及 0／1／2／10 步 × 1／2／4 rank 整场逐位检查，[`t*=1` 试算](../Benchmarks/RefinedSphere3D/v13_d96_l4_t1_trial_20261204.json)和[`t*=20` 试算](../Benchmarks/RefinedSphere3D/v13_d96_l4_t20_trial_20261204.json)已输出真实中心截面；后者的[近壁检查](../Benchmarks/RefinedSphere3D/v13_d96_l4_t20_nearwall_20261204.json)未发现迎风切格负切向速度，但后期载荷、网格和界面敏感性尚待验收，Re=250 物理验收未放行。V13 的公式与几何闭合条件见[方法契约](IBM/METHOD.md)。

V14 只扩展带反射输运的稀疏案例包，允许入口和出口采用不同的 L0 缓冲层宽度。`sphere.sponge_width_cells` 仍为两端共同默认值；`sphere.inlet_sponge_width_cells`、`sphere.outlet_sponge_width_cells` 可分别覆盖它。显式提供任一新键便写 V14，即使两个宽度相等；未提供新键的历史输入仍写 V13。V14 `Header` 在原宽度行写入入口、出口两个整数；读取旧 V13 时，单个宽度映射到两端，维持原碰撞阻尼。两端缓冲层仅作用于 L0，最细层 Surfel 及其反射输运支撑都须离各自缓冲层至少一格。V14 是出口宽度敏感性测试所需的输入契约，尚未通过物理验收。

每层常驻一份 AA 分布函数和一层 ghost；`RefinedDriver` 每个 L0 步推进第 ℓ 层 `2^ℓ` 步，完成后对未被下层覆盖的单元做体积加权复合诊断。`CoarseFineBoundary` 只在界面壳暂存出射与入射方向，按八个细体积的逐方向物理分布函数拆分／合并；细层虚拟外壳只流移，碰撞仍仅在有效细格执行。分层生产入口支持复合标量诊断、终态复合宏观截面和 10＋50 粗步纯推进计时；启用 `lbm3d.timing=1` 时需设 `lbm3d.metrics_interval=0`，避免计时窗包含诊断归约。紧凑整场摘要仍只用于单层入口；验证构建的分层 FIFO 按需输出各层有效区 19 分量，供测试脚本在内存中比较，不保存整场文件。补丁自身不设通用格数下限：父层两格边距是算法条件；V11 Surfel 另需满足最细层支撑留边。实际补丁厚度及关注区域到界面的距离须按局部特征尺度、界面误差和载荷收敛选择。四层 16³ 补丁未通过 TGV 密度精度门槛，64³ 的无力全周期 TGV 已与全细 512³ 参考对照；TGV 精度结果不能外推到开边界或 Surfel 球体。

`lbm3d_preprocess` 根据案例输入，在所有 MPI rank 上用 `VisMF` 并行写出四分量 FP64 `InitialMacros`（顺序为密度、三维速度）；V4 `Header` 保存物理范围、网格块、网格分块参数、固定的 `dimensionless` 单位约定、边界、体积力及可选的块到 rank 推荐映射；所有数据和包头写完后，以同目录重命名发布 `Complete` 标记。求解器只从案例包取得网格与几何，不再要求包内 `inputs` 文件。`case.kind=uniform` 始终可用：`case.rho/ux/uy/uz` 指定密度与速度（默认 1、0、0、0），可选的 `case.force_x/y/z` 指定均匀体积力；`case.boundary_x/y/z` 逐轴选择 `periodic`（默认）或 `no_slip_wall`，并与 `geometry.is_periodic` 核对。求解器程序选择本次运行映射，读取各 rank 的宏观初态，从运行输入读取黏度，再将物理设置、显式网格配置与内存初态回调交给 `Driver`。例如：

```sh
mpiexec -n 2 build-preprocess-cpu/lbm3d_preprocess \
  Benchmarks/TGV3D/inputs_smoke_64 case.kind=tgv package.path=/shared/tgv-case
mpiexec -n 4 build/lbm3d/lbm3d \
  package.path=/shared/tgv-case physics.nu=0.06 max_step=100 amrex.the_arena_init_size=0
```

自定义前处理案例调用 `InitialMacroWriter::Fill` 时，逐格回调由本 rank 的多个 OpenMP 主机线程共享调用；回调应只读、线程安全、对同一格点返回确定结果，并声明 `noexcept`。接口在编译期检查只读调用和 `noexcept`，避免异常越过 OpenMP 并行区域。

Surfel 前处理可从输入文件分别读取 `surfel.clipping_fraction`、`surfel.area_fraction`、`surfel.grazing_fraction`、`surfel.fluid_zero_fraction` 和 `surfel.target_partition_fraction`；未设置时依次采用 `1e-12`、`1e-12`、`1e-12`、`1e-12`、`1e-10`。它们分别控制格宽尺度的几何裁剪、格面面积尺度的小面片剔除、近切向方向筛选、格体积尺度的近零流体分类，以及反射目标分配相对体积检查；输入须为有限正数，其中裁剪与近零流体比例小于 `0.5`，其余比例小于 `1`。前处理在日志中输出实际采用的值；改变参数须重新生成案例包。以 FP64 机器精度定义的舍入护栏和案例包完整性检查是固定数值契约，集中使用有名称的常量，不作为案例调参项。

TGV、方管案例脚本先调用前处理程序生成临时包，再调用同一个 `lbm3d`；脚本不运行 CMake。求解器的可选运行诊断为 `lbm3d.metrics_interval`（在线密度、动能与正性）、单层的 `lbm3d.field_summary=1`（最终 23 个紧凑字段摘要），以及 `lbm3d.sample_plane_path` 配合 `lbm3d.sample_plane_axis` 和单层的 `lbm3d.sample_plane_index` 或分层必需的物理坐标 `lbm3d.sample_plane_position`（最终宏观场截面）。`lbm3d.sample_points_input/output` 可读取 CSV 中的物理坐标，输出终态稀疏宏观量，分层时取最细有效层。验证构建启用 `-DLBM_ENABLE_TEST_HOOKS=ON` 后，另可使用 `lbm3d.timing=1`（第 11～60 步计时）和 `LBM_FIELD_FIFO`（向 FIFO 输出有效区 19 个存储分量，仅用于逐字节测试）。这些操作集中在应用层 `RunDiagnostics`，`Driver` 与数值核心不解析案例种类。生产构建默认关闭测试钩子。

各 rank 只读取当前映射下属于自己的 `MultiFab` 网格块，不由根 rank 收集整场初始场。求解器只在设备上暂存一个网格块的四分量宏观量，将其转换成 AA 初始分布函数；本 rank 的输入 `MultiFab` 保存在主机内存，读取完成后释放。CPU 前处理默认省略推荐映射，由 CUDA 求解器按本次 rank 和设备重新分区。需要保存前处理布局作专项分析时可设 `package.save_mapping=1`；只有 rank 数及逐 rank 主机、GPU 配置签名完全匹配时求解器才采用它，CPU 前处理写出的签名不会与 CUDA 求解器匹配。设置 `package.mapping_detail=1` 可打印求解器实际采用的块 ID 和格点数。[CPU 包重映射与分布式读取记录](../Tests/preprocess_cpu_mapping_20261206.json)覆盖 V4、V6、V13 包及方管 slab 布局。损坏的映射在读取时直接报错；同一个案例包可在不同 rank 数下运行。`lbm3d` 不链接 TGV 或方管案例代码，运行机器上的所有 rank 都需要访问同一案例包目录。

案例包是初态输入，时间步从 0 开始；它不承担 Restart。V4 增加固定的无量纲标记，旧 V3 包须用当前前处理程序重新生成。运行时须通过 `max_step`、`stop_time` 或 `lbm3d.wall_time_limit_s` 设置停止条件；前处理不会把步数写入案例包。黏度由求解器运行输入确定，不保存在案例包中；网格块划分取自案例包，运行时只可改变块到 rank 的映射。`InitialMacros` 是案例输入文件，不是数值测试的全场诊断输出。

当前只支持初值启动：读取四分量宏观场，从第 0 步生成分布函数。规划中的精确 Restart 将读取 19 分量 FP32 偏差场并恢复 AA 步数和时间，不重新生成平衡态；相应的 `fMultiFab` 并行 I/O 尚未实现。存储语义与验收要求见[实施任务](../LBM3D实施任务.md#按需启动的-fp32-分布函数-io)。

`-DLBM_BUILD_BENCHMARK_CASES=OFF` 可在 CPU 前处理构建中只保留均匀场入口，不编入 TGV、方管和球体开发案例。CPU 安装包导出 `LBM3D::caseio` 和前处理公共头文件；CUDA 安装包导出 `LBM3D::solver` 和求解器读取案例包所需的 `LBM3D::caseio`。外部案例须分别使用与其 AMReX 后端相匹配的安装前缀。求解器案例的 CMake 配置例如：

```cmake
find_package(LBM3D 0.1 CONFIG REQUIRED)
include(AMReXTargetHelpers)
add_executable(my_case main.cpp)
target_link_libraries(my_case PRIVATE LBM3D::solver)
setup_target_for_cuda_compilation(my_case)
```

`lbm3d_lifecycle_contract`、`lbm3d_wall_boundary_contract` 和 `lbm3d_final_state_contract` 是独立的验证目标，关闭 TGV 案例构建后仍可显式构建；对应脚本与 16³ 输入位于 `Tests/Core`。壁面验证命令：

```sh
cmake --build build/lbm3d --target lbm3d_wall_boundary_contract
python3 Tests/Core/T13_wall_boundary.py \
  build/lbm3d/lbm3d_wall_boundary_contract /path/to/new-wall-run
```

该脚本检查 1／2／4 卡下三类组合（两轴周期、一轴周期、全壁面），每类推进 11 步，核对壁面链接逐位回弹、存储质量与物理读取器质量一致、质量守恒和第 1／2／10／11 步有效区 19 个存储分量的整场逐字节一致；还检查单轴周期配置不成对与几何周期性不匹配时明确退出。字段通过 FIFO 流式比较，不写全场文件。新边界条件仍需单独的物理流动验收。

配置案例时须同时提供 LBM3D 安装位置和构建求解器时使用的 AMReX。安装包导出公开头文件、求解器与案例包静态库，以及求解器当前构建的分布函数存储精度编译定义；不包含输入解析适配层与 TGV 案例。包配置会拒绝精度或后端不匹配的 AMReX。

`Tests/PackageConsumer` 是源码树外的最小求解器案例及前处理案例。安装后单独配置、构建并运行：

```sh
cmake -S Tests/PackageConsumer -B /path/to/consumer-build \
  -DLBM3D_DIR=/path/to/lbm3d-install/lib/cmake/LBM3D \
  -DAMReX_DIR=/path/to/amrex/lib/cmake/AMReX \
  -DCMAKE_CXX_COMPILER=/path/to/c++ \
  -DCMAKE_CUDA_COMPILER=/path/to/nvcc -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build /path/to/consumer-build
ctest --test-dir /path/to/consumer-build --output-on-failure
```

`70` 是当前 V100 工作站的架构值，其他 GPU 须改用对应架构。在本工作站，CMake 使用 `/usr/bin/c++`，AMReX 的 `MPI::MPI_CXX` 依赖提供系统 Open MPI 头文件和链接选项；不要把 `CMAKE_CXX_COMPILER` 设为 `mpicxx` 后再让 NVCC 单独编译 CUDA 源文件。安装包求解器示例直接设置 `SolverParameters` 的黏度和最大步数，初始化静止宏观场并检查两个 AA 步的全局质量；前处理示例从初始宏观场写出并重新读取 V4 案例包。两者均独立于生产程序入口。

构建目录默认启用混合精度。AMReX 仍须为双精度；已有构建目录会保留 CMake 缓存值，运行前应检查 `LBM_DISTRIBUTION_FP32=ON`。GPU 工作站使用系统 `/usr/bin/mpicxx` 构建的三维 CUDA AMReX，并用同一套系统 Open MPI 链接 LBM3D；该 MPI 未启用 CUDA 支持。

前处理输入需要与案例边界配置相符的三轴 `geometry.is_periodic` 和三向等距网格。所有长度、时间、密度、速度、运动黏度和力密度均采用同一套无量纲标度；数值约定 `dt=dx`，格点传播速度为 1。求解器运行时必须显式给出无量纲 `physics.nu`，不存在空气物性默认值。方管案例另需 `duct.force_y`。求解器启动时另给 `max_step`、`stop_time` 或正值 `lbm3d.wall_time_limit_s` 至少一种停止条件。`max_step=0` 可只执行初始化；`stop_time` 在完成某一步且该步物理时间达到目标时停止。`lbm3d.wall_time_limit_s` 默认为 0（不启用壁钟停止），普通案例无需设置；`lbm3d.progress_interval` 控制问题无关的步数日志间隔，默认 100。

求解器检查网格间距、松弛时间、力密度及初始状态的有限性与正密度；状态读取接口须在 `InitData()` 后使用。运行结束时，求解器程序总会检查有效区分布函数及宏观量有限且密度为正；在线标量诊断仍由 `lbm3d.metrics_interval` 按需开启。`Driver` 不计算全局质量。案例可按需在所有 MPI rank 共同调用 `LBM3D::TotalMass()`。TGV 初始场使用 `tgv.U0`。当前体积力限于恒定均匀力密度；入口／出口仅支持 x-low 均匀速度、x-high 固定密度及 y/z 周期的未物理验收路径；没有其他非周期边界、重网格、重启或求解结果全场输出。
