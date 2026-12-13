# A1–A4 格点碰撞重构验证

2026-12-12，使用当前工作区源码。对照构建仅将 `AdvanceAA.cpp`、`Collision.H`、`PhysicalPopulations.H` 恢复到 `8489f3d`，其余源文件保持一致。工作区另有未提交变更，因此对照构建不等于整个历史提交。

## 范围和实现

- [格点碰撞](../../Source/LBM3D/Collision.H) 统一计算矩、选择半步力或 Type II 修正、调用一次局部松弛模型并逐方向求碰撞后值。保留标准 BGK 公式和 Guo 前因子。只提供分子松弛模型，没有新增湍流状态、参数或运行时模型开关。
- [AA 主推进](../../Source/LBM3D/AdvanceAA.cpp) 保留 19 个方向先读后写、零海绵强度转常规路径、FP32 偏差编码和奇偶地址映射。[IBM 采样入口](../../Source/LBM3D/PhysicalPopulations.H) 在覆写前按相同顺序得到 FP64 值，继续禁止附加海绵源。采样对照验证的是编码后的逐位一致性。
- 工作分组、Halo Begin/Finish、奇偶步修正时机、层间递归、分区和分布式 I/O 均未修改。没有新增整场暂存、GPU 启动、MPI 消息或全局同步。功能检查不用于推断大规模集群效率。

## 构建与验证

工作站使用单机四卡，Release，CUDA 12.2、架构 70、系统 MPI。同步源码、用例与测试后按 SHA-256 核对，在独立目录新建构建。GPU 使用 `/home/hanbo/workspace/LBM/deps/amrex-26.11-install-3d-mpi-cuda`，FP32 存储开启，验证构建开启测试钩子，生产构建关闭。CPU 使用 `/home/hanbo/workspace/LBM/deps/amrex-26.11-cpu-omp-eb-install-20261212`，MPI/OpenMP、EB 开启，测试钩子关闭。

| 检查 | 结果 |
| --- | --- |
| 本地模块边界、风格、Python 单测 | 依赖与安装头闭包、风格通过。三组共 119 项，117 通过，2 项缺外部案例数据跳过 |
| [AA 双缓冲参考](aa_double_buffer_contract.cpp) | 0、1、2、10、100、1000 步无差异。新增有力及无力各 1、2 步、全部 19 个方向的采样流移对照无差异 |
| T08 和 T11 跨构建比较 | T08 通过。另复用 T11 的 FIFO 比较器，同一 128³ 包、分块 32、ν=0.000025，旧单卡对新 1/2/3/4 卡，10、11 步全部逐字节相同 |
| T14 方管 | 16、32、64 档相对 L2 误差 0.005592、0.001397、0.000356，观测阶 2.001、1.972。32 档 1/2/4 卡通过 |
| T24、T62、T71 | 开放面含 12000 步、稀疏海绵、V18 非凸多次反射均通过 |
| T33 | CPU 4 rank 写包，分布式读包检查通过；关闭钩子的生产求解器四卡 10 粗步通过 |

补充检查通过：

- `lbm3d_sponge_force_exclusion`、`lbm3d_sparse_sponge_contract`，以及 1/2/4 rank 的 `lbm3d_equilibrium_sponge_response`、`lbm3d_far_field_response`。负强度用例按预期在初始化拒绝；T65 三方向有限窗诊断完成，不据此判断物理吸收率。
- 1/2/4 rank 的 `lbm3d_step_correction_contract`、`lbm3d_reflected_population_gather_contract`、`lbm3d_reflected_population_gpu_contract`、`lbm3d_reflected_target_routes_contract`。
- T34 使用 T33 的 V18 包，0/1/2/10 粗步各 1/2/4 rank，共 12 组通过。各步四层全场跨分区逐位一致。未进行球体长程物理验收。

T11 两步全场字节流 SHA-256 分别为 `f95cd4ab43447cdafa8ea9ec741e1f5e9e6f220bdb9e75db22dd9db967f9fc10` 和 `497dcf71fcfcc4ee62698465668951d3f7aa40c3ddd2933b71300ab842686fcd`。未保存全场。

## SquareDuctScaling

T16，4 张 Tesla V100-SXM2-32GB，实际 1/2/4 rank 映射通过 y 向分区检查。每组预热 10 步、纯推进 50 步，交错重复三次取中位数。默认最大块长 64、阻塞因子 8。512 强扩展采用 512×1024×512 总域，横截面两轴最大块长 512。下列效率仅描述本次工作站测量，未对改动前版本做同条件性能对照。

T14 和 T16 首次调用的相对路径在脚本切换工作目录后失效，改用绝对路径重跑。128 档与其他作业重叠的计时已弃用。保留独立运行的三档计时和实际块映射。

| N 与原始记录 | 强扩展 2 卡 | 强扩展 4 卡 | 弱扩展 2 卡 | 弱扩展 4 卡 |
| --- | ---: | ---: | ---: | ---: |
| [128](../../Benchmarks/SquareDuctScaling/cell_collision_20261212_n128.json) | 89.36% | 76.92% | 88.69% | 74.24% |
| [256](../../Benchmarks/SquareDuctScaling/cell_collision_20261212_n256.json) | 91.80% | 88.86% | 91.06% | 90.22% |
| [512](../../Benchmarks/SquareDuctScaling/cell_collision_20261212_n512.json) | 89.62% | 86.98% | 92.83% | 91.69% |
