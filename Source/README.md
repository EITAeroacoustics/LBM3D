# LBM3D 求解器

当前构建要求三维 CUDA、MPI、双精度 AMReX；唯一已验证案例为单层全周期 TGV。问题无关的数值核心固定采用 D3Q19、二阶平衡态、BGK 和原地 Alternating Access（AA）。求解器通过 AMReX 的 `ParallelFor`、`amrex::Gpu` 和 `MultiFab` 接口执行 GPU 计算与数据管理。

## 模块与数据流

| 模块 | 职责 |
| --- | --- |
| `Solver/Driver.*` | 初始化、步循环、停止条件和间隔质量日志 |
| `LBM3D/LBM3D.*`、`LBM3D/InitializeState.cpp` | 物理参数、网格和状态分配、案例初始化调用 |
| `LBM3D/D3Q19.H`、`Equilibrium.H`、`Moments.H` | 固定速度集、平衡态和格点宏观量 |
| `LBM3D/PhysicalPopulations.H` | 只读物理分布函数访问与按需宏观量计算 |
| `LBM3D/AdvanceAA.cpp` | AA 奇偶步碰撞与流移；单次 GPU 推进内完成 BGK 更新 |
| `LBM3D/HaloExchange.cpp`、`Internal/HaloExchange.H` | 内部通信计划、一层紧凑界面交换与奇步反向散布 |
| `LBM3D/Problem.H` | 案例交付的初始化函数与边界条件选择 |
| `LBM3D/ProblemInit.H` | 案例宏观初始场回调与统一平衡态写入 |
| `Benchmarks/TGV3D/` | TGV 初始场、字段摘要、TGV 指标、薄程序入口和回归测试 |

主程序初始化 AMReX 后，将案例定义的 `Problem` 交给 `Driver`。案例只提供初始宏观场函数，并选择边界条件；TGV 在 `Benchmarks/TGV3D/Problem.cpp` 选择周期边界，输入文件中的 `geometry.is_periodic` 必须与之相符。当前 AA 实现只支持全周期边界。`lbm3d_solver` 公开案例所需的求解器头文件，通信实现头文件仅供库内部编译；TGV 的 `Problem.cpp` 编入独立案例库，供 `lbm3d` 主程序及测试目标共用。新的全周期案例可在自己的目录构造 `Problem` 并链接 `lbm3d_solver`，无需修改核心。

`Driver::Run()` 启动初始化并控制步数、物理时间和壁钟时间；一个 `Driver` 只运行一次，独立重算需创建新实例。`LBM3D::AdvanceOneStep()` 只推进一步，且须在初始化完成后调用；AA 奇偶步实现是求解器私有步骤。`LBM3D` 借助 AMReX `AmrMesh` 切分网格，当前只创建 level 0。案例的初始化回调必须调用 `InitialStateWriter::Fill()` 恰好一次，提供每个有效格点的密度和三维速度；求解器统一计算 D3Q19 平衡态并编码存储值，不创建整场宏观量副本。`physics.nu` 和网格尺寸仍是通用求解参数，由输入文件设置。

求解器常驻一份 19 分量分布函数场和一层 ghost，不常驻整场密度或速度。每个格点在碰撞时计算 FP64 宏观量；质量、TGV 指标和最终摘要从分布函数按需归约。AA 偶步在本地反向存储碰撞结果并填充 ghost，奇步从邻居读取、向邻居位置散布，再把 ghost 中的新值送回拥有有效单元的进程。完成步数决定物理方向解释，无第二份分布函数场。

`LBM3D::MakePhysicalPopulationReader()` 返回 GPU 可用的只读读取器：完成步数为偶数时从本格点的第 `q` 个存储分量读取，奇数时从上游邻居的反向分量读取；两者都由核心还原为 FP64 物理 `f_q`。读取器捕获当前 AA 奇偶状态，仅在下一次 `AdvanceOneStep()` 前有效；异步诊断应在推进前完成，之后重新获取读取器。它也可按需计算密度和速度，不分配宏观场。案例用户仍只提供初始宏观量，并从诊断结果查看宏观物理量。原始 `DistributionState()` 仅作为归约所需的存储容器，不能直接把其分量当成物理方向。

`HaloExchange` 在构造时使用 AMReX `getFB(IntVect(1), periodicity)` 获取分块交叠和进程归属，按 D3Q19 方向裁剪并缓存固定通信计划；每步交换只读取该计划并使用预分配缓冲。正向填充与反向散布共用执行流程；MPI 缓冲只装需要的分布函数值。计划缓存 FAB 地址，因而在其生命周期内不能重新定义对应分布函数场。AMReX 普通 `FillBoundary` 无法按该界面的实际方向裁剪分量，现保留专用交换器。

## 存储精度

默认使用 `fMultiFab`，以 FP32 存储 `g_q=f_q-w_q`；`w_q` 为全局静止平衡态（ρ₀=1、u=0）的 D3Q19 权重。初始化和碰撞写回时才转换为 FP32，Halo 直接搬运 `g_q`。读取时还原为 FP64，宏观量、平衡态、碰撞和诊断归约始终使用 FP64。混合精度已通过 Re=1600 TGV 与公开 DNS 的常规标量精度检查，详见 [TGV 测试说明](../Benchmarks/TGV3D/TESTS.md)。`-DLBM_DISTRIBUTION_FP32=OFF` 保留供历史复现或专项调查。

## 构建与运行

```sh
cmake -S . -B build/lbm3d -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_PREFIX_PATH=/path/to/amrex-3d
cmake --build build/lbm3d --parallel 4
build/lbm3d/lbm3d Benchmarks/TGV3D/inputs_physics_64
```

构建目录默认启用混合精度。AMReX 仍须为双精度；已有构建目录会保留 CMake 缓存值，运行前应检查 `LBM_DISTRIBUTION_FP32=ON`。输入需要全周期、三向等距网格、`physics.nu`、步数或停止时间；TGV 另有 `tgv.U0`。`lbm3d.mass_check_interval` 控制质量日志间隔，摘要程序的 `lbm3d.tgv_metrics_interval` 控制在线指标。当前没有体积源、非周期边界、重网格、重启或全场输出。
