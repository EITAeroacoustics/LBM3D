# exaflow 支持清单

0.2.0 开发版须[重新生成案例包与断点](../Examples/README.md#升级旧算例包)。含速度入口或密度出口的旧 V25 包可从初态运行，旧入口或旧密度出口断点须由原程序续算。下表引用的历史验收仅记录对应版本的物理证据，不能作为新文件格式已通过定版验收的依据。

依据[硬性规范](LBM-development-standard.md)维护。表中每一行均采用三维固定立方格、[D3Q19](../Source/Model/D3Q19.H)、BGK 三阶平衡态、原地 AA。采用 FP32 偏差存储、FP64 计算和累加。正式运行包包含 CPU 前处理器和 CUDA/MPI 求解器。开发中的 CPU 求解器使用独立构建目录及安装前缀，`LBM_CPU_SOLVER=ON` 与仅前处理的 `LBM_PREPROCESS_ONLY=ON` 互斥。CPU 写包只验证数据准备。完整配置组合与排斥规则见[输入手册](../Examples/InputNames.md)。

| 工况与网格 | 模型、外力和边界 | 并行范围与证据 | 状态 |
| --- | --- | --- | --- |
| CPU 求解，单层与固定加密 | 层流和 Smagorinsky，周期涡、体积力方管、轴向进出口和带缓冲的固定球体 | 单机 MPI/OpenMP，详见[构建与跨后端复测](../Tests/Core/BackendProbe.md#mpiopenmp-求解器)。逐位对照限于实测的编译配置、处理器及步窗 | 开发验证，未纳入正式运行包 |
| TGV 周期立方体，单层 | Smagorinsky，无外力，三轴周期 | [LES 集成复核](../Tests/Reviews/les_main_20261219/M3.md)中的历史时程与谱，限定原算例资源 | 限定通过 |
| H48/L7、H35/L4 双初态，单层 | Smagorinsky、定常流向体积力、光滑平壁 Spalding，横向和流向周期 | [三个统计窗](../Tests/Reviews/les_main_20261219/M3.md)，单机，跨卡校对不扩大统计签收范围 | 限定通过 |
| 固定单体短窗，四层 2:1 | Smagorinsky，无体积力，EB2 普通反射，速度入口、密度出口、远场 | [原流程](P0.7-signoff.md)与 [V24 复验](../Tests/Reviews/v24_4329fc5f/README.md)，限单机 32 帧启动窗和指定跨卡续算 | 限定通过，仅流程 |
| 固定加密 EB2 单体，最细层有面元 | `eb_wmles`，正系数 Smagorinsky，零体力。L0 Type II 海绵联用限[开发复测](../Benchmarks/CurvedWMLES/les_sponge.md)，既有验收范围不变。曲壁 Spalding 或 PGE-WM | [单卡、双卡及续算](../Benchmarks/CurvedWMLES/merge_check.md)，D48 上每种壁面律的末态 AA 摘要在不同分区间一致。另有 [D48～D96 网格敏感性研究](../Benchmarks/CurvedWMLES/long75/README.md) | [原入口长时程](../Benchmarks/CurvedWMLES/README.md#原速球体长时程限制)有 Ma 越限。[入口正则化复测](../Benchmarks/CurvedWMLES/velocity_limit.md)与[定密度出口研究](../Benchmarks/CurvedWMLES/outlet.md)分别限于对应闭合和实测窗口，仍有弱增长与声反射。阻力、压力与声学尚未物理验收 |
| 固定体气动力、壁压和噪声物理签收 | [项目目标](../项目目标.md)限定的静止外形 | 尚无本阶段签收证据 | P1 暂停 |

[开发测试](../Tools/regression_selection.md)还覆盖层流、均匀流、组合边界和静止多体。多节点性能待验证。冻结制品的结论仅适用于对应版本，平壁统计和普通反射的流程验收均不能外推到曲壁模型。产品范围见[项目目标](../项目目标.md#适用范围)。本版不提供学生隔离 SDK。
