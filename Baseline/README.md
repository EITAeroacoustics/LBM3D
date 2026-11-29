# 原始 iLBMReX 外部 AMReX 基线

此目录只提供构建入口。`iLBMReX/Source` 中的数值计算代码不作修改；CMake 将它直接编入基线可执行文件，并链接独立安装的 AMReX。构建目录中的 IBM 临时副本把上游 `AMREX_PARTICLES` 的数值式预处理判断改为存在性判断，以适配将该宏定义为空值的 AMReX 26.11；TGV 初始场另由本目录的薄头文件适配上游调用签名。两处均不改变基线求解公式。

当前基线入口仅支持三维 CUDA，需使用 CMake 3.25 及以上、CUDA 工具链和已安装的三维 AMReX。示例：

```sh
cmake -S Baseline -B build/baseline-3d \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_PREFIX_PATH=/path/to/amrex-3d \
  -DLBM_CASE=TGV3D
cmake --build build/baseline-3d --parallel 4
```

`LBM_CASE` 可选 `TGV3D`、`SquareDuct_flow`。TGV3D 使用本目录的薄适配头文件，将初始场接到上游的旧 `initdata` 签名，并保持基线振幅 `U0=0.02`；`TGV3D/analyze.cpp` 与 `TGV3D/compare.cpp` 编译为历史分析工具，用于复核 P1 基准 plotfile。

基线固定以 `LBM_USE_IBM=0` 编译推进路径。上游核心的其他源文件仍依赖原 IBM 符号，因此构建时保留相应上游实现及本地临时预处理适配；当前项目不提供 IBM 构建或运行选项。

强扩展测量单独配置 `-DLBM_BASELINE_TIMING=ON`。`make_timed_core.py` 将原始 `AmrCoreLBM.cpp` 复制到构建目录，仅在第 101 步开始前、第 600 步结束后添加 GPU 同步、MPI 计时归约与打印。历史基线计时段包含原求解器每步的质量归约和日志输出；根目录当前 `LBM_TIMING=ON` 则在 TGV 驱动中只计预热后 500 步的数值推进，两种步时口径不能直接对比。强扩展输入关闭 plotfile/checkpoint，因此不含磁盘流场写出。`Benchmarks/TGV3D/run_strong.py` 保存三个重复测量及二进制、输入校验值。

工作站三维 AMReX 配置：26.11，CUDA，double，MPI，particles，`CMAKE_CUDA_ARCHITECTURES=70`，`AMReX_CUDA_FASTMATH=OFF`。源码、二进制和运行结果各自独立存放，构建日志随基线报告保存。
