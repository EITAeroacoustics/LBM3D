# ExaFlow 版本基线

## 版本与兼容性

| 标识 | 含义 | 使用方式 |
|---|---|---|
| `exaflow-wmles-lbm-static-v1.0.0` · `3f0ac75e` | 首个静态网格 WMLES-LBM 求解器源码标签 | 复现首版时按标签检出。日常开发记录实际提交和本地差异 |
| `LBM3D 0.1.0` | 首版 [CMake 工程版本](CMakeLists.txt) | 构建与安装包可能显示这个版本。仅凭它无法确定 Git 提交 |
| V24 | CPU 前处理生成的案例包格式 | 前处理与求解器配套使用。旧格式须按[迁移步骤](Examples/README.md#升级旧算例包)重新生成 |
| HDF5 V2 | 求解器精确断点格式 | 保留原包和整个断点目录。分片归档还须保留入口 inode、配置及全部分片。核对模型身份和恢复条件。改变壁面律或采样高度后从包初态重算 |

首版包含[固定曲壁 Spalding 和 PGE-WM](Benchmarks/CurvedWMLES/merge_check.md)，默认分区为 AMReX `weighted_sfc`。复现原分区选择时显式设置 `run.mapping = automatic` 并省略 `run.mapping_weights`。比较性能时还要核对实际块归属、卡数和计时窗口。版本标签记录源码，验证范围按[支持清单](Docs/LBM-support.md)逐项查阅。

## 如何确定比较起点

在源码工作树中记录 `git rev-parse HEAD` 和 `git status --short`。复核相对首版的改动时可运行以下命令。若评估另一批改动，请换成相应起点。

```sh
git diff --stat exaflow-wmles-lbm-static-v1.0.0
python3 -B Tools/plan_regression.py --base exaflow-wmles-lbm-static-v1.0.0 --explain
```

选择器只生成计划。涉及 LES 或壁面函数时应保留模型相关检查。实测与复用范围按[回归说明](Tools/regression_selection.md)记录。

## 从输入到结果

[程序与数据流](LBM3D软件功能设计.md#从几何到声压)和[模块职责](LBM3D软件功能设计.md#模块职责)说明案例包、推进状态与结果的关系。

## 计算与输出范围

按[求解与模型](LBM3D软件功能设计.md#求解与模型)核对配置，按[采样、归档与恢复](LBM3D软件功能设计.md#采样归档与恢复)区分科学场、声学归档和精确断点。

## 历史基线

- `exaflow-core-baseline-20261215` 记录核心架构重构阶段，详见[定版记录](Tests/Reviews/exaflow_core_20261215/README.md)。当时的开发分支、待办和启动命令保留在[旧版基线说明](https://github.com/EITAeroacoustics/LBM3D/blob/3f0ac75e30fe9f9b68e0156c3ddb87523ac257de/BASELINE.md)。
- `exaflow-les-baseline-20261219` 用于追溯 [LES 和平壁通道](Tests/Reviews/les_main_20261219/M3.md)的限定验收。固定曲壁接入后的证据另见[曲壁复验](Benchmarks/CurvedWMLES/merge_check.md)。
- [历史手册、专项计划与复验记录](Docs/Archive/README.md)按原版查阅。当前工程范围和多节点验证计划见[实施任务](LBM3D实施任务.md)。
