# LBM3D

LBM3D 是面向三维低马赫流动的 CUDA/MPI 求解器。数值核心与具体流动问题分离，案例提供初始宏观场、逐面边界条件和可选的均匀体积力。当前案例包括单层全周期 Taylor–Green 涡（TGV）和流向周期、四壁无滑移的 Strack–Cook 方管。核心固定采用 D3Q19、二阶平衡态、BGK 碰撞和原地 AA 流移，AMReX 负责网格分块与 GPU 并行。

默认构建使用 FP64 运算、FP32 静止平衡态偏差存储。混合精度已在 Re=1600 的全周期 TGV 中通过公开 512³ 谱方法 DNS 的常规标量精度检查，现作为确定路线，不再例行复核其结果或误差。FP64 存储选项仅用于历史复现或明确的专项调查。当前不包含其他非周期边界类型、IBM、局部加密或 VLES。

MPI 通信固定通过主机暂存缓冲区；GPU 工作站的默认构建使用系统 Open MPI。默认网格分块为 64。

默认构建只生成 `lbm3d_preprocess` 与 `lbm3d` 两个程序：前者并行生成含初始宏观场、网格、边界与体积力的案例包，后者在 HPC 上并行读取并运行。均匀场前处理入口始终可用；TGV 和方管开发案例可选择编入前处理程序。案例包中的推荐块到 rank 映射仅在运行环境匹配时采用，其他情况由 AMReX 重新分区。命令及数据格式见[并行案例包](Source/README.md#并行案例包)。

从 [GitHub 仓库](https://github.com/EITAeroacoustics/LBM3D) 获取源码。构建需要独立安装的三维 CUDA、MPI、双精度 AMReX；具体命令与模块说明见[求解器说明](Source/README.md)。TGV 输入和运行方法见[TGV 案例](Benchmarks/TGV3D/README.md)，公开 DNS 验收和单卡容量结果见[TGV 测试](Benchmarks/TGV3D/TESTS.md)；方管解析对照见[方管案例](Benchmarks/SquareDuct/README.md)，独立的强弱扩展测试见[SquareDuctScaling](Benchmarks/SquareDuctScaling/README.md)。

[项目目标](项目目标.md)记录后续能力规划，[实施任务](LBM3D实施任务.md)记录依赖与验收条件。冻结的 P1 双精度标量和紧凑场对照保存在 [reference_p1_fp64.json](Benchmarks/TGV3D/reference_p1_fp64.json)。

开发者首次启用提交前风格检查时运行 `python3 -m pip install pre-commit==4.3.0` 和 `python3 -m pre_commit install`；PR 自动检查改动代码风格及 CPU 单元测试。工具版本、命名约定与提交前数值审查规则见 [AGENTS.md](AGENTS.md)。这些检查不代替 CUDA 构建和数值回归。
