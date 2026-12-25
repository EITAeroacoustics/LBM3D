# exaflow

**exaflow 是研究静止物体低马赫数绕流噪声的三维数值声学风洞。** CPU 前处理生成网格和案例包，GPU 求解器计算流场、载荷并采集积分面数据，独立 FW-H 工具计算远场测点声压。LBM3D 是其三维格子玻尔兹曼数值核心。

**固定 L 形单体已通过流程验收。** 原试验只采集了启动阶段的 32 帧数据，可用于复跑和检查流程，尚不能据此比较真实外形的声级或设计优劣。[验收报告](Docs/P0.7-signoff.md) · [支持清单](Docs/LBM-support.md)

可在固定加密 EB2 单体上启用[曲壁 Spalding 或 PGE-WM](Benchmarks/CurvedWMLES/wall_io.md)。[单卡和双卡验证](Benchmarks/CurvedWMLES/production_results.md)覆盖数值回归，压力和气动力尚待物理验收。

## 从哪里开始

| 目的 | 入口 |
|---|---|
| 了解产品范围与开发进度 | [项目目标](项目目标.md) · [实施任务](LBM3D实施任务.md) |
| 第一次运行 | [用户手册](Examples/README.md#第一次运行) · [均匀流模板](Examples/UniformFlow/) · [参数说明](Examples/InputNames.md) |
| 计算固定外形及声压 | [固定 STL](Examples/FixedSTL/) · [风洞试验包](Tools/AcousticTunnel/README.md) · [独立声学工具 exaflow-fwh.tar.gz](Docs/FWH-install.md) |
| 核对模型和结果 | [方管](Benchmarks/SquareDuct/README.md) · [TGV](Benchmarks/TGV3D/TESTS.md) · [LES 与平壁 WMLES](Tests/Reviews/les_main_20261219/M3.md) · [局部加密](Benchmarks/Refinement/README.md) |

## 从配置文件运行

安装后将 [UniformFlow](Examples/UniformFlow/) 整个目录复制到可写的共享目录。进入副本，确认两个程序在 PATH 中，并为求解进程分配一张 GPU。使用无量纲输入，目标 Ma < 0.3。

```sh
mpiexec -n 2 exaflow_preprocess --check-config preprocess.inputs
mpiexec -n 2 exaflow_preprocess --config preprocess.inputs
mpiexec -n 1 exaflow --check-config run.inputs
mpiexec -n 1 exaflow --config run.inputs
```

每次预检应输出 `CONFIG_OK` 并正常退出。求解预检依赖已生成的案例包。计算结束后按[结果说明](Examples/README.md#核对结果)检查日志和探针文件。

**版本兼容性**　请配套使用同一版本的前处理与求解程序。本工作树采用 V24 案例包和 HDF5 V2 断点。[升级旧案例](Examples/README.md#升级旧算例包)需在新目录重新前处理并从初态计算。旧计算续算请保留原程序、原包和对应断点。

## 构建、案例与开发

[CPU 前处理](Source/Preprocess/README.md)使用 MPI/OpenMP，[GPU 求解器](Source/README.md#构建与运行)使用 CUDA/MPI。两者分别使用独立的三维双精度 AMReX 安装和构建目录。生产读写要求 Parallel HDF5 启用 Subfiling，MPI 支持 `MPI_THREAD_MULTIPLE`。

- [功能与接口](LBM3D软件功能设计.md) · [开发接口](Source/CoreExtensions.md) · [运行包构建](Tools/package_runtime.sh) · [安装后验证](Examples/README.md#安装后验证)
- [开发规则](AGENTS.md) · [关联回归](Tools/regression_selection.md) · [历史基线](BASELINE.md)
