# LBM3D 求解器

当前构建只运行三维 CUDA、MPI、FP64 计算、D3Q19、单层全周期 TGV，分布函数采用 Alternating Access（AA）。默认以 FP64 存储分布函数；编译选项 `LBM_DISTRIBUTION_FP32=ON` 启用实验性 FP32 存储。构建时检查 AMReX 的三维、MPI、CUDA 和双精度配置。

源码中的 `amrex::Gpu` 是 AMReX 的内存、复制与同步接口；`ParallelFor` 和 `AMREX_GPU_DEVICE` 也是 AMReX 的并行接口。当前后端由构建时选用的 CUDA 版 AMReX 决定，求解器源码不直接调用 CUDA 运行时 API。

| 模块 | 职责 |
| --- | --- |
| `LBM3D/D3Q19.H`、`LBM3D/Equilibrium.H`、`LBM3D/Moments.H` | 固定速度集、二阶平衡态与宏观量计算 |
| `Solver/Driver.cpp` | 步循环、停止条件与间隔质量日志 |
| `LBM3D/InitializeState.cpp` | D3Q19 设备数据、网格与分布函数场分配、案例初始化调用 |
| `LBM3D/LBM3D.cpp`、`LBM3D/AdvanceAA.cpp` | 物理参数、单层状态与 AA 单步推进 |
| `LBM3D/HaloExchange.cpp` | 同层分布函数的紧凑 MPI/GPU 交换 |
| `LBM3D/ProblemInit.H` | 案例初始场回调接口 |
| `Benchmarks/TGV3D/` | 初始场、在线指标与无全场回归 |

主程序初始化和结束 AMReX；`lbm3d::Driver` 构造 `lbm3d::LBM3D`，并在 `Run()` 中初始化场和执行运行控制。案例在构造 Driver 前验证自身参数，并用 `lbm3d::ProblemInit` 回调直接初始化分布函数。TGV 计时使用 `Driver::Run()` 的回调，场摘要在运行结束后由案例程序计算，不进入求解器核心。`LBM3D` 继承 AMReX `AmrMesh` 管理网格切分和分配，当前只创建 level 0。默认分布函数使用一份 19 分量 FP64 `MultiFab` 和一层 ghost；混合精度构建使用同布局的 AMReX `fMultiFab`，每个分量以 FP32 存储相对全局静止平衡态的偏差 `g_q=f_q-w_q`（`ρ₀=1`、`u=0`）。碰撞读取时以 FP64 还原 `f_q`，宏观量、平衡态、松弛计算和诊断归约均为 FP64；不常驻整场宏观量。质量日志直接归约还原后的分布函数，TGV 在线指标与最终宏观场摘要按 AA 奇偶步按需派生。D3Q19 权重在设备端为 FP64，离散方向保持整数。初始化只写有效单元。AA 偶步在本地反向存储碰撞结果并填充 ghost；奇步从邻居读取、碰撞后向邻居位置散布，再将写入 ghost 的结果送回拥有有效单元的进程。`IsAAFlipped()` 从已完成步数的奇偶性推算分布函数解释，不另存一份状态。

`LBM3D` 按当前全周期路线用域尺寸构造 AMReX `Periodicity`；`HaloExchange` 只接收这一索引空间通信拓扑。它用 AMReX `getFB(IntVect(1), periodicity)` 确定 FAB 交叠、跨域映射和进程归属，再按 D3Q19 方向裁剪到实际读写的界面数据。构造时缓存分布函数的 FAB 地址和 GPU 标签，因此交换对象的整个生命周期内不能重新定义该分布函数场。MPI 缓冲区只发送当前构建的存储值：默认发送 FP64 物理分布函数，混合精度构建发送 FP32 偏差；方向和法向由双方推算。AA 正向填充与反向散布共用打包、收发与同步流程，没有双缓冲 Pull 模式。

AMReX 内置 `FillBoundary` 可完成偶步 ghost 填充，但不能按分量裁剪单侧界面；`SumBoundary` 对 ghost 做加法，不符合奇步覆盖语义。因此保留 `HaloExchange` 处理紧凑界面通信。

输入指定 `physics.nu`、三向等距网格、步数和全周期几何；TGV 案例另用 `tgv.U0` 设置初始振幅。AA 是唯一存储路线，无需存储路线参数。非周期几何会报错；当前代码没有体积源、IBM、重网格、重启或全场 plotfile/checkpoint 的实现。TGV 摘要程序的 `lbm3d.tgv_metrics_interval` 控制在线质量、动能、正性和有限性指标。首步、末步以及 `lbm3d.mass_check_interval` 指定的间隔检查并记录全局质量；其余步不写进度日志。

三维 CUDA 构建：

```sh
cmake -S . -B build/lbm3d -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_PREFIX_PATH=/path/to/amrex-3d
cmake --build build/lbm3d --parallel 4
build/lbm3d/lbm3d Benchmarks/TGV3D/inputs_physics_64
```

混合精度使用独立构建目录，并在配置时增加 `-DLBM_DISTRIBUTION_FP32=ON`；AMReX 仍须以双精度构建。该模式是实验性路线，数值精度需与默认 FP64 构建分别验收。

TGV 输入与回归见 [Benchmarks/TGV3D/](../Benchmarks/TGV3D/)。
