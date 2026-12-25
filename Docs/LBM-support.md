# exaflow 支持清单

依据[硬性规范](LBM-development-standard.md)维护。表中每一行均采用三维固定立方格、[D3Q19](../Source/Model/D3Q19.H)、BGK 三阶平衡态、原地 AA。此清单限定于 FP32 偏差存储、FP64 计算和累加、CPU 前处理与 CUDA/MPI 求解的维护范围。CPU 写包只验证数据准备。完整配置组合与排斥规则见[输入手册](../Examples/InputNames.md)。

| 工况与网格 | 模型、外力和边界 | 并行范围与证据 | 状态 |
| --- | --- | --- | --- |
| TGV 周期立方体，单层 | Smagorinsky，无外力，三轴周期 | [LES 集成复核](../Tests/Reviews/les_main_20261219/M3.md)中的历史时程与谱，限定原算例资源 | 限定通过 |
| H48/L7、H35/L4 双初态，单层 | Smagorinsky、定常流向体积力、光滑平壁 Spalding，横向和流向周期 | [三个统计窗](../Tests/Reviews/les_main_20261219/M3.md)，单机，跨卡校对不扩大统计签收范围 | 限定通过 |
| 固定单体短窗，四层 2:1 | Smagorinsky，无体积力，EB2 普通反射，速度入口、密度出口、远场 | [流程验收](P0.7-signoff.md)，单机单卡及指定双卡续算 | 限定通过，仅流程 |
| 固定体气动力、壁压和噪声物理签收 | [项目目标](../项目目标.md)限定的静止外形 | 尚无本阶段签收证据 | P1 暂停 |

[开发测试](../Tools/regression_selection.md)另有层流、均匀流、组合边界和静止多体等回归用例。用例存在不代表物理签收。本版的适用范围见[项目目标](../项目目标.md#适用范围)。冻结 LES 基线上的固定 STL 保留普通反射。当前版本可显式启用[固定单体曲壁 WMLES](../Benchmarks/CurvedWMLES/production_results.md)，证据限单机一至两卡软件验证。本版不提供学生隔离 SDK。多节点性能尚未验证，冻结制品的结论仅适用于对应版本。
