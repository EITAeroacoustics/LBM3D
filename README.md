# LBM3D

本项目开发面向 Ma<0.3 的三维 CUDA 格子玻尔兹曼求解器。LBM3D 固定采用 D3Q19，以独立安装的 AMReX 管理网格、并行和 GPU 执行。

第一阶段三维 TGV 基线已验收；当前构建只保留全周期 TGV 的 FP64 AA 路线，不包含双缓冲 Pull、物理壁面或 IBM。后续开发再分别处理静态局部加密、局部时间推进和 VLES；旋翼算例在求解器开发完成后启动。

项目定位与验收口径见[项目目标](项目目标.md)，待办和依赖见[实施任务](LBM3D实施任务.md)，当前模块与构建方法见[求解器说明](Source/README.md)。

使用 `git clone https://github.com/EITAeroacoustics/LBM3D.git` 获取源码。根目录 CMake 构建 `lbm3d`，要求独立安装的三维 CUDA、MPI、FP64 版 AMReX。P1 双精度计算结果的标量与紧凑场摘要保存在 [TGV 对照数据](Benchmarks/TGV3D/reference_p1_fp64.json)，供现行精度回归使用。
