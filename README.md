# ExaFlow 静态网格 WMLES-LBM 求解器

ExaFlow 用三维格子玻尔兹曼方法（LBM）计算静止物体的低马赫数绕流、载荷与声源数据。CPU 前处理生成固定网格和案例包，GPU 求解器在单层或固定加密层级上推进流场。独立的 FW-H 工具读取积分面归档，计算远场测点声压。

**首版源码基线**为 `exaflow-wmles-lbm-static-v1.0.0`（`3f0ac75e`）。默认采用层流模型和普通反射。壁面模化大涡模拟（WMLES）需要在求解配置中显式启用。版本标识、案例包和断点的区别见[版本与兼容性](BASELINE.md)。

## 选择壁面模型

| 工况 | 在 `run.inputs` 中选择 | 适用范围 |
|---|---|---|
| 普通固定壁面 | `wall.model = resolved`（默认） | 层流或 Smagorinsky LES。固定 STL 使用普通 EB2 反射 |
| [平壁通道](Examples/ChannelWMLES/README.md) | `wall.model = spalding` | 单层、x/z 周期、y 两侧无滑移 |
| [固定曲壁](Benchmarks/CurvedWMLES/wall_io.md) | `wall.model = eb_wmles` | 固定加密 EB2 单体，零体力，无 Type II 海绵。曲壁律默认 Spalding，可选 `wall.law = pge` |

平壁和曲壁 WMLES 均要求 `turbulence.model = smagorinsky` 和正的 `turbulence.cs`。平壁统计只在指定通道工况下通过验收。曲壁已验证单卡、双卡与跨卡续算，压力和气动力仍待独立物理验收。固定 L 形单体的 32 帧数据只验证了声学流程，无法据此判断声级精度或比较方案优劣。详见[支持清单与验证证据](Docs/LBM-support.md)。

## 从哪里开始

| 目的 | 入口 |
|---|---|
| 了解适用范围与开发进度 | [项目目标](项目目标.md) · [实施任务](LBM3D实施任务.md) |
| 第一次运行 | [用户手册](Examples/README.md#第一次运行) · [均匀流模板](Examples/UniformFlow/) · [参数说明](Examples/InputNames.md) |
| 计算固定外形及声压 | [固定 STL](Examples/FixedSTL/README.md) · [非凸体](Examples/NonconvexSTL/README.md) · [风洞试验包](Tools/AcousticTunnel/README.md) · [独立声学工具 exaflow-fwh.tar.gz](Docs/FWH-install.md) |
| 核对模型和结果 | [方管](Benchmarks/SquareDuct/README.md) · [TGV](Benchmarks/TGV3D/TESTS.md) · [LES 与平壁 WMLES](Tests/Reviews/les_main_20261219/M3.md) · [局部加密](Benchmarks/Refinement/README.md) |

## 从配置文件运行

首次运行建议复制 [UniformFlow](Examples/UniformFlow/) 模板。在已安装的环境中，将 `EXAFLOW_ROOT` 指向安装根目录，并在可写的共享目录执行以下命令。求解阶段需要一张 GPU。

```sh
export PATH="$EXAFLOW_ROOT/bin:$PATH"
cp -R "$EXAFLOW_ROOT/share/exaflow/UniformFlow" my-flow
cd my-flow
mpiexec -n 2 exaflow_preprocess --check-config preprocess.inputs
mpiexec -n 2 exaflow_preprocess --config preprocess.inputs
mpiexec -n 1 exaflow --check-config run.inputs
mpiexec -n 1 exaflow --config run.inputs
```

两次预检都应输出 `CONFIG_OK`。求解预检需要已写完的案例包。完成 100 步后，`centerline.csv` 应包含 1 行表头和 30 行数据。[核对结果](Examples/README.md#核对结果)后再修改模板。

## 构建、案例与开发

[CPU 前处理](Source/Preprocess/README.md)使用 MPI/OpenMP，[GPU 求解器](Source/README.md#构建与运行)使用 CUDA/MPI。两者分别使用独立的三维双精度 AMReX 安装和构建目录。生产读写要求 Parallel HDF5 启用 Subfiling，MPI 支持 `MPI_THREAD_MULTIPLE`。

- [功能与接口](LBM3D软件功能设计.md) · [开发接口](Source/CoreExtensions.md) · [运行包构建](Tools/package_runtime.sh) · [安装后验证](Examples/README.md#安装后验证)
- [开发规则](AGENTS.md) · [关联回归](Tools/regression_selection.md) · [版本基线](BASELINE.md)
