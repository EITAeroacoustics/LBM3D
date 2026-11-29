# AA 方向性 halo 与 AMReX 26.11 通信 API 评估（2026-11-29）

当前范围：三维全周期 TGV、FP64、D3Q19、单层 AA。目标是保留每个方向实际访问的界面值、奇偶步数值结果及 MPI/team 行为。

| AMReX API | 能做什么 | 作为当前 halo 平替的缺口 |
| --- | --- | --- |
| `FillBoundary(scomp,ncomp,nghost,period,cross)` | 从邻盒有效区填目标 ghost；可指定连续分量与对称 ghost 厚度 | AA 偶步可用，但按每个标签的全部所选分量填完整 ghost；无法对不同 `q` 指定相反的单侧界面及切向裁剪。D3Q19 需要棱区，`cross=true` 不能解决。 |
| `ParallelCopyToGhost` | 将另一个 FabArray 的数据复制到目标 ghost | 仍按盒交叠与连续分量复制，不能表达 `q` 相关的紧凑区域；也不能把 AA 奇步结果从 ghost 送回源有效区。 |
| `SumBoundary` | 从 ghost 向重叠的有效区归并 | 操作为求和；AA 奇步要将唯一的新分布函数值覆盖到拥有者有效单元，直接调用会把旧值相加。 |
| `ParallelCopy` | 在源/目标 FabArray 之间按盒交叠 COPY/ADD，可指定 ghost 范围 | 没有单次调用的每 `q`、每界面方向掩码。若另建 19 组界面布局与暂存场再调用，相当于重新实现打包，增加状态和调度。 |
| `OverrideSync` | 同步重叠的有效区值 | 面向有效区重叠，不能把 AA 写入 ghost 的值直接送回非重叠的 cell-centered 有效区。 |

依据：[AMReX 26.11 `FabArray` 接口声明](https://github.com/AMReX-Codes/amrex/blob/26.11/Src/Base/AMReX_FabArray.H)、[AMReX 官方通信说明](https://amrex-codes.github.io/amrex/docs_html/Basics.html)。其中 `SumBoundary` 是加法而 `FillBoundary` 不写有效单元，属于接口明示的语义；对本项目 AA 奇步不能直接覆盖的结论由这些语义与当前存储更新方式推得。

当前 [`HaloExchange.cpp`](../../Source/Solver/HaloExchange.cpp) 已复用 AMReX `getFB(IntVect(1), periodicity)` 的 FAB 交叠、周期偏移和 MPI 归属标签，仅保留每个 `q` 所需的裁剪、设备打包以及 AA 奇步反向散布。方向和面法向不进入 MPI 缓冲区。128³ TGV 的两卡 rank 0 发送 163840 个 FP64 值；同一 AMReX FB 标签若传完整一层 19 分量，相当于 662112 个值，当前约为 24.7%。这是通信值计数，不是 `FillBoundary` 的实测耗时。

结论：若要求相同的紧凑传输量和 AA 奇偶步覆盖语义，AMReX 26.11 没有直接平替的单个 `MultiFab` 调用。把偶步改为普通 `FillBoundary` 虽可得到所需 ghost，却会增加通信量并保留奇步自定义路径，当前不简化整体实现。保持基于 `getFB` 的方向性 halo。

## AA 单路径清理验收

当前 CMake 构建目标只有 `lbm3d`、`lbm3d_tgv3d` 和 `lbm3d_tgv3d_summary`；双缓冲推进、Pull 标签、方管目标与案例、旧写盘测试脚本已从当前源码移除。上游 iLBMReX 和 P1 历史记录未改；P1 基线构建所需的分析程序保留。工作站普通与独立计时 CUDA 构建通过，普通和计时二进制各完成两步无全场短程运行。

工作站 `runs/corelbm-aa-only-final-quick` 的快速测试通过：64³/128³ 的 0、32、64 物理时间满足 9/9 P1 物理检查和 6/6 标量参考检查；128³ 的 10、11 步在 1/2/4 卡通过。六个精度检查点的字段摘要和指标、奇偶步三档卡数的字段摘要和指标，均与本次清理前的 `runs/corelbm-valid-init-aa` 逐项相同。`two_buffer`、非周期、正的 plot 间隔、预设外力等旧输入被明确拒绝；上述新运行目录没有 plotfile 或 checkpoint。
