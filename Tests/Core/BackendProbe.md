# CPU 与 CUDA 共用计算探针

从同一份源码构建两个可选的 `lbm3d_backend_probe` 目标。CPU 端使用前处理器依赖，CUDA 端使用求解器依赖。探针固定检查 FP32 存储与 FP64 计算，没有链接求解器或更改生产执行策略。使用新的输出目录，单秩各运行一次。

```sh
python3 -B Tools/incremental_build.py "$CPU" lbm3d_backend_probe
python3 -B Tools/incremental_build.py "$GPU" lbm3d_backend_probe
"$CPU/lbm3d_backend_probe" amrex.the_arena_init_size=0 > "$out/cpu.log"
"$GPU/lbm3d_backend_probe" amrex.the_arena_init_size=0 > "$out/gpu.log"
python3 -B Tests/Core/check_backend_probe.py "$out/cpu.log" "$out/gpu.log"
```

- 以 AMReX Box 的坐标为独立参考，检查负原点、非整组尾部及大于 32 位的 Halo 偏移。大盒只分配选中的点。
- CUDA 端在计时前调用生产路径的 `BorrowedDeviceAddress`，要求接受非空 AMReX `DeviceVector` 的首地址和第二分量地址，拒绝普通栈变量地址。CPU 端不执行该检查。
- 对无力及有力 D3Q19 碰撞各选取 17 种输入。用 Python 独立参考检查 646 个分布值和质量、动量。FP64 采用探针规定的绝对舍入界，FP32 编码须逐位一致。
- 对正常及注入两项越界值的输入，检查联合归约的异常数、首个异常位置和过滤后的最大值。该结果不适用于有序的 IBM 载荷累加。
- 在同一设备上交错执行固定 128 线程与 AMReX 默认配置，检查每个分布值、存储位及尾部哨兵。计时只包括启动及流同步，不代替整包基准。

容量与恢复测试中，T75、T77、T81、T83 使用 `--default-mapping-only` 省略分区和权重参数。仍按各自矩阵切换进程数。未指定此开关时保留历史复现行为。
