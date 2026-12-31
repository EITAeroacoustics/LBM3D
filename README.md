# ExaFlow 静态网格 WMLES-LBM 求解器

ExaFlow 用三维格子玻尔兹曼方法（LBM）计算静止物体的低马赫数绕流、载荷与声源数据。CPU 前处理生成固定网格和案例包，GPU 求解器在单层或固定加密层级上推进流场。独立的 FW-H 工具读取积分面归档，计算远场测点声压。

**0.2.0 开发版须重新前处理。** 新程序拒绝旧案例包、断点和采样归档。请将原始配置和几何复制到新工作目录，移除旧的 `restart.path`，为所有输出指定新路径。见[升级步骤](Examples/README.md#升级旧算例包)和[本代数据契约](Source/README.md#数据代次)。

[首版标签与兼容性](BASELINE.md) · [支持范围与验证证据](Docs/LBM-support.md) · [当前任务](LBM3D实施任务.md)

## 选择壁面模型

| 工况 | 在 `run.inputs` 中选择 | 适用范围 |
|---|---|---|
| 普通固定壁面 | `wall.model = resolved`（默认） | 层流或 Smagorinsky LES。固定 STL 使用普通 EB2 反射 |
| [平壁通道](Examples/ChannelWMLES/README.md) | `wall.model = spalding` | 单层、x/z 周期、y 两侧无滑移 |
| [固定曲壁](Benchmarks/CurvedWMLES/wall_io.md) | `wall.model = eb_wmles` | 固定加密 EB2 单体，零体力，允许 L0 Type II 缓冲。曲壁律默认 Spalding，可选 `wall.law = pge` |

默认采用层流模型。启用 WMLES 须设置 `turbulence.model = smagorinsky` 和正的 `turbulence.cs`。平壁统计只适用于指定通道，曲壁气动力、压力与声级精度仍待独立物理验收。

## 从哪里开始

| 目的 | 入口 |
|---|---|
| 了解适用范围与开发进度 | [项目目标](项目目标.md) · [实施任务](LBM3D实施任务.md) |
| 第一次运行 | [安装与模板](Examples/README.md#选择模板) · [参数说明](Examples/InputNames.md) · [离线图文手册](Docs/Manual/README.md) |
| 计算固定外形及声压 | [固定 STL](Examples/FixedSTL/README.md) · [非凸体](Examples/NonconvexSTL/README.md) · [风洞试验包](Tools/AcousticTunnel/README.md) · [独立声学工具 exaflow-fwh.tar.gz](Docs/FWH-install.md) |
| 核对模型和结果 | [方管](Benchmarks/SquareDuct/README.md) · [TGV](Benchmarks/TGV3D/TESTS.md) · [局部加密](Benchmarks/Refinement/README.md) · [模型验证](Docs/LBM-support.md) |

## 从配置文件运行

安装后在可写的共享目录按[首次运行步骤](Examples/README.md#第一次运行)复制 UniformFlow 模板。先用 CPU 预检并写入案例包，再用一张 GPU 预检和求解。两次预检都应输出 `CONFIG_OK`。完成 100 步后，按[结果说明](Examples/README.md#核对结果)检查 `centerline.csv` 的表头和 30 行数据。

## 构建、案例与开发

本分支统一使用启用 UCX 的 Open MPI 5.0.11。切换版本须在新目录重建并行 HDF5、两套 AMReX、ExaFlow 和 SDK 使用方。先将同一 MPI 前缀的 `bin` 加入 PATH，显式指定 `MPI_C_COMPILER`、`MPI_CXX_COMPILER` 和 `MPIEXEC_EXECUTABLE`。使用独立工具链前缀安装时可设 `-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON`，安装后核对运行包 `runtime.txt`。详见[运行环境](Docs/LBM-project-constraints.md#测试范围与资源限制)。

[CPU 前处理](Source/Preprocess/README.md)使用 MPI/OpenMP，[GPU 求解器](Source/README.md#构建与运行)使用 CUDA/MPI。两者分别使用独立的三维双精度 AMReX 安装和构建目录。两端都要求 Parallel HDF5，统一使用同步 MPIO。`auto` 与 `mpio` 等效，不读取历史分片归档。详见[驱动选择与旧档兼容](Source/README.md#并行-hdf5-归档)。

- [功能与接口](LBM3D软件功能设计.md) · [开发接口](Source/CoreExtensions.md) · [运行包构建](Tools/package_runtime.sh) · [安装后验证](Examples/README.md#安装后验证)
- [开发规则](AGENTS.md) · [关联回归](Tools/regression_selection.md) · [历史资料与审查索引](Docs/Archive/README.md)
