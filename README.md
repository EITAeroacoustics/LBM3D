# LBM3D

LBM3D 是面向三维低马赫流动研究的 CUDA/MPI 求解器。AMReX 管理网格、分布和 GPU 并行；当前数值核心采用 D3Q19、三阶速度平衡态、BGK 碰撞和原地 Alternating Access（AA）流移。求解器支持单层网格与固定 2:1 局部加密，使用无量纲输入，目标马赫数 Ma<0.3。

## 从配置文件运行

已部署的用户请从[使用手册](Examples/README.md)和[均匀流模板](Examples/UniformFlow/)开始。两个程序均支持 `--check-config 文件` 预检与 `--config 文件` 正式运行。[参数说明](Examples/InputNames.md)列出必填项、单位、默认值和边界约束。安装时模板与手册位于 `share/lbm3d/`。

部署人员可将两套独立构建的运行组件安装到同一发布目录。以下示例使用已编译的 CPU 和 CUDA 生产构建，测试钩子关闭。

```sh
cmake --install build-preprocess-cpu --component Runtime --prefix "$PWD/runtime"
cmake --install build-solver --component Runtime --prefix "$PWD/runtime"
```

发布目录仅含两个程序、模板和用户手册。需在目标机配置匹配的 CUDA、MPI、OpenMP 和动态库环境。完整开发库仍分别安装到独立目录。

开发者可查阅[参数映射](Examples/InputMapping.md)。下文基准脚本和专用案例仍使用 AMReX 原生输入。旧单组探针已统一到分组接口，详见[迁移说明](Examples/README.md#从旧版单组探针迁移)和[验证记录](Tests/Reviews/user_config_20261212.md)。

## 已验证完成的目标

下表的 TGV 精度、方管解析剖面及四层 TGV 物理结果来自二阶平衡态构建，保留为对应版本的验收记录；当前三阶平衡态尚须重新验证这些物理判据。短程位级一致性、容量和扩展记录也只对各自记录中的版本与配置成立。

| 目标 | 已完成的验收与适用范围 |
| --- | --- |
| TGV 数值精度 | 二阶平衡态构建以 FP64 运算、FP32 静止平衡态偏差存储，在 Re=1600 全周期 TGV 的 128³／256³／512³ 计算中通过项目设定的公开谱方法 DNS 标量误差判据；该结论只适用于记录中的版本与工况。[DNS 验收记录](Benchmarks/TGV3D/dns_re1600_mixed_20261130.json) |
| 壁面与均匀体积力 | 二阶平衡态构建的流向周期、四壁无滑移 Strack–Cook 方管通过 16／32／64 横向网格的解析剖面对比和收敛阶判据，并在 1／2／4 卡下通过一致性检查。[方管验收记录](Benchmarks/SquareDuct/validation_20261202.json) |
| AA 多卡正确性 | 128³ TGV 在第 10／11 步的有效区 19 个存储分量于 1／2／4 卡间逐字节一致；核心运行控制、长程稳定性和 CUDA 内存检查也已通过各自的专项门槛。[核心交付核查](Tests/core_validation_20261201.json) |
| 固定四层局部加密 | V10 案例包保存 0～3 级、逐级 2:1 的嵌套区域与初始宏观场。二阶平衡态构建的全周期、零体积力 TGV 四层 64³ 补丁对全细 512³ 参考，在相同物理时刻的全域密度 RMS 为 `8.0e-6～9.7e-6`，约占初态密度扰动的 5%～6%；复合守恒与有效分布函数正性通过，0／1／2／10 粗步的 1／2／4 卡整场存储逐字节一致。16³ 补丁的 TGV 密度精度未通过，不能将此结论外推至任意分辨率。[加密验收说明](Benchmarks/Refinement/README.md) |
| 分层 Surfel 联合数值路径 | V13/V15/V17 在最细层使用球面 Surfel 反射输运，支持稀疏矩形块固定加密；V15 增加 y/z 开放远场，V17 增加 L0 六面稀疏缓冲。T34 的 0／1／2／10 粗步 × 1／2／4 rank 检查及 V17 小网格检查验证有效区 19 分量逐字节一致与复合质量。这是短程数据流门槛，尚不构成 Re=250／100／300 球体物理验收。[联合契约](Benchmarks/RefinedSphere3D/README.md) |
| 单卡容量 | 2026-11-30 在 V100 32 GB、`amrex.the_arena_init_size=0` 下，`max_grid_size=64` 通过 720³，`max_grid_size=128` 通过 744³；各包含 10 步试算和 100 步持续运行。容量数值对应记录中的版本、设备与配置。[容量记录](Benchmarks/TGV3D/capacity_limits_20261130.json) |
| 多卡扩展 | 方管强弱扩展检验覆盖 `N=128／256／512` 三档。最近一次 `N=512` 统一检验在指定工作站上得到 2／4 卡强扩展效率 93.71%／93.00%，弱扩展效率 94.85%／94.12%；只计入 10 步预热后的 50 步推进。512 档强扩展总域为 `512×1024×512`，以保证单卡基线可运行。[测试方法与各档结果](Benchmarks/SquareDuctScaling/README.md)、[512 档原始记录](Benchmarks/SquareDuctScaling/scaling_20261207_n512_both.json) |
| 核心与案例包复用 | CUDA 安装包提供单层 `LBM3D::solver`、固定层级 `LBM3D::hierarchy` 和 `LBM3D::caseio`；CPU 前处理安装包提供读写目标。源码树外案例已分别构建运行。[核心交付核查](Tests/core_validation_20261201.json)、[CaseIO 复用回归](Tests/review_fixes_validation_20261203.json) |

## 当前程序能力

- CPU 的 MPI/OpenMP 构建生成 `lbm3d_preprocess`，CUDA/MPI 构建生成 `lbm3d`。前处理程序根据案例并行写出四分量 FP64 初始宏观场及网格、边界和均匀体积力设置；案例包不保存前处理 rank 归属，求解器由 AMReX 按本次 MPI 进程数分配网格块并分布式读取。当前内置均匀场、全周期 TGV 和方管开发案例；`sphere_static` 从闭合凸体 STL 读取几何，使用固定最细层 Surfel 反射输运路径，支持可选的初始均匀速度及局域尾流扰动。球体物理验收未完成。
- 数值核心以一份 19 分量分布函数场和一层 ghost 推进。默认将 `g_q=f_q-w_q` 存为 FP32，宏观量、平衡态及碰撞运算使用 FP64；不常驻整场密度和速度。编译选项 `LBM_DISTRIBUTION_FP32=OFF` 只用于历史复现或专项调查。
- 支持周期面、静止无滑移壁面、理想滑移／对称面及其组合，并可施加恒定均匀体积力；单层和固定分层球体案例的对称面可与速度入口／密度出口组合。非海绵格点的体积力使用 Guo 力项与半步速度修正；海绵强度为正的格点按确定路线跳过 Guo 力。`HaloExchange` 只交换界面所需方向的存储值，MPI 数据经主机缓冲区暂存。
- 固定局部加密按层分布式读取四分量初态，递归执行每级两个子步，以守恒体积拆分／合并耦合粗细界面。V10 用于全周期、零体积力、无 Surfel 的静态嵌套区域；V13/V15/V17 在稀疏矩形块层级的最细层放置固定球面 Surfel；V13 可使用 y/z 镜面对称面。V15 支持 y/z 开放远场，V17 可在开放面设置 L0 稀疏缓冲层。相邻层固定 2:1，每个子区距父区边缘至少两父格；Surfel 支撑格须留在最细层内部，开边界缓冲只作用于 L0 且与首个细层 patch 隔开。补丁没有统一的物理最小厚度，须按界面位置和载荷收敛选择。
- `Driver` 管理初始化、逐步推进与停止条件。求解器程序按需输出标量指标、紧凑字段摘要或宏观场截面；固定步窗计时和逐字节状态流仅在验证构建中启用。

目前只支持从初始宏观场开始计算；精确 Restart、通用全场结果输出、已通过物理验收的 Surfel IBM、动态重网格、Surfel 与局部加密的球体物理验收以及 VLES 尚未完成。多节点部署与性能仍待专项验收。[项目目标](项目目标.md)记录后续方向，[实施任务](LBM3D实施任务.md)记录交付条件。

## 构建、案例与开发

从 [GitHub 仓库](https://github.com/EITAeroacoustics/LBM3D) 获取源码。前处理需要三维 MPI/OpenMP/双精度 AMReX；求解器需要独立的三维 CUDA/MPI/双精度 AMReX。前处理的职责、构建和案例包生成见[前处理说明](Source/Preprocess/README.md)，求解器模块与运行接口见[求解器说明](Source/README.md)。TGV 的输入和测试见[TGV 案例](Benchmarks/TGV3D/README.md)与[测试说明](Benchmarks/TGV3D/TESTS.md)；方管的解析对照和并行扩展分别见[方管案例](Benchmarks/SquareDuct/README.md)与[扩展测试](Benchmarks/SquareDuctScaling/README.md)。冻结的 P1 FP64 对照保存在 [reference_p1_fp64.json](Benchmarks/TGV3D/reference_p1_fp64.json)。

开发者首次启用提交前风格检查时运行 `python3 -m pip install pre-commit==4.3.0` 和 `python3 -m pre_commit install`。PR 自动检查改动代码风格及 CPU 单元测试；命名和提交前审查规则见 [AGENTS.md](AGENTS.md)。CUDA/MPI 数值门槛在 GPU 工作站执行。
