# T21 与 T16 的 MPI 退出专项

2026-12-15，单机 Linux，系统 Open MPI 与 PMIx 均为 4.1.2-2ubuntu1。使用 [IB01／IB02 候选](../ibm_odd_20261215/README.md)的原始程序，核对交付清单 1,125 项和本轮诊断文件。二进制、输入与报告摘要见[证据](evidence.json)。

**已复现一种能产生相同报错的退出时序。原始两次失败缺少同期退出链，原因仍未确认。经用户批准，两项转为本候选的非阻断环境风险，可进入代码定版流程。** 仅改测试与取证，未动求解器、Halo、IBM、MPI 参数文件或系统设置。以下数据均不用于性能或物理验收。

## 定版处置

2026-12-15，用户授权仅限本次 IB01／IB02 候选的 T21 单卡薄域和 T16 256 档双进程 CPU 写包。两项首次运行均保留失败，相关批次不计入性能验收。专项复测和独立最小程序支持将退出时序列为环境风险，不能据此追认首次成功或断定根因。代码定版仍需核对其他必需项。本项决定不授权提交、打标签或发布。

- [较早的 UCX 512 基线批次](../t16_ucx_20261215/README.md#首次失败与独立复测)缺少求解日志和内层退出码，无法归为这两起事件。该基线的原判定保留。基线与 IB01／IB02 的有效 512 批次使用不同求解程序，SHA-256 前缀分别为 `bf2e61819238` 和 `ab31bed8198c`。当前候选须使用自身完整批次核验。
- 任一新异常、失去复现一致性、发现程序缺陷或数据不完整时，立即重新审查相关路径。仍按新作业失败处理，先留证，再定位。保持 [MPI 退出取证要求](../../../Tools/stabilization_workflow.md#t16-异常退出取证)。
- **集群运行可靠性单独验收，当前未执行。** 在目标调度器、MPI／PMIx 和共享存储环境记录版本与映射，核对多节点前处理、GPU 推进、跨分区断点续算的进程退出状态、作业状态和输出完整性。按实际运行时采集注销证据。单机退出复测不代替此项。

## 原始失败能说明什么

- [T21](../ibm_odd_20261215/mpi_exit.json) 单卡两格薄域，x/y 开放面和 z 对称面，0、1、2、10 步的差异均为零。[测试程序](../../Core/symmetry_mirror_contract.cpp)由 AMReX 管理结束。启动器报 rank 0 异常，原脚本只保存失败状态，精确退出码未知。
- T16 的 256 档弱扩展在两进程 **CPU 前处理** 写包后失败，启动器返回 1。[前处理程序](../../../Source/Preprocess/preprocess.cpp)先执行 AMReX 清理，再显式调用并检查 MPI_Finalize。仅凭 AMReX 的结束信息无法确认 MPI 注销完成。
- 两次都没有可关联的 PMIx 回调、真实 rank PID 与内核回收记录。错误提示中的 PID 0 无法用于关联。对照只覆盖这两条路径，不对之前 512 档或其他事件作追溯归因。

## 受控对照

四条路径分别是单进程和双进程的最小 MPI 求和程序、原 T21 单卡用例、原 T16 两进程前处理。最小程序仅初始化、归约、检查结果并结束，无 AMReX、CUDA 或求解器依赖。单进程沿用默认 MPI 传输选择，双进程沿用工作站 UCX 和 NUMA 绑定。无注入的 52 次中，最小程序占 48 次，T21、T16 各 2 次。

独立测试库在所有 rank 到达末次 PMIx_Finalize 入口后设置同步点。只控制本次隔离会话内已核对父子关系的 mpirun。每行按启动次数统计，超时和系统回收按进程数统计。

| 条件 | 启动次数 | PMIx 超时 | 系统回收码为 0 | 启动器非零 |
|---|---:|---:|---:|---:|
| 无注入 | 52 | 0 | 78/78 | 0 |
| 注销期间暂停 0.4 秒 | 4 | 0 | 6/6 | 0 |
| 暂停 3 秒，恢复后才允许发送注销请求 | 4 | 0 | 6/6 | 0 |
| 注销期间暂停 3 秒，超时后在测试库中额外保留进程 1.8 秒 | 4 | 6 | 6/6 | 0 |
| 注销期间暂停 3 秒，恢复时所有 rank 已退出待回收 | 8 | 12 | 12/12 | 8 |

72 次启动共 108 个进程，逐 PID 检查 MPI 初始化、进入与返回、atexit、wait4 和 ORTE 状态。最后一行每条路径各复现两次，12 个进程均出现 `TERMINATED WITHOUT SYNC`，8 次启动器均返回 1。18 次超时的 PMIx 调用窗口约 2.005～2.010 秒，均返回 0。受控 T21 各步仍为零差异，T16 各次存在 Complete 且 Header 摘要相同，未比较整个案例包。

**超时本身不足以预测启动器退出码。** [PMIx 4.1.2 客户端](https://github.com/openpmix/openpmix/blob/v4.1.2/src/client/pmix_client.c#L949-L1068)设有两秒定时器，回调和超时都能唤醒等待者。两条路径都可能打印 `finalize sync received`。需要区分 `finwait_cbfunc received` 和 `finwait timeout fired`。[Open MPI 注销回调](https://github.com/open-mpi/ompi/blob/v4.1.2/orte/orted/pmix/pmix_server_gen.c#L106-L162)设置注销标志。[进程退出处理](https://github.com/open-mpi/ompi/blob/v4.1.2/orte/mca/odls/base/odls_base_default_fns.c#L1615-L1695)检查已注册进程时，若尚未看到注销标志，即使子进程返回 0 也可能判为未同步退出。不同进程的合并输出顺序不能证明标志设置的时刻。

## 日常取证与回归

[T21](../../Core/T21_symmetry_mirror.py)现保存程序 SHA-256、逐用例命令和启动器退出码。[退出诊断脚本](../../Core/trace_mpi_exit.py)增加两个专项入口，要求每个 rank 的 PID 对应唯一 PMIx 回调。超时、缺少证据、异常回收或启动器非零均判失败。原四卡 T16 诊断入口仍可用。仅在上述工作站版本采集，需 mpicxx、strace 和独立空目录。以下变量依次指定源码根目录、T21 验证程序、CPU 前处理程序和 T16 原始弱扩展双进程输入的绝对路径。输入须使用相对目录 package。

```sh
probe="$SRC/Tests/Core/trace_mpi_exit.py"
OMP_NUM_THREADS=2 python3 -B "$probe" --case t21 trace21 "$T21" \
    test.grid_size=4 test.short=0 test.all_axes=0 test.half_height=2 \
    test.z_slab_mapping=0 test.open_x=1 test.open_y=1 amrex.the_arena_init_size=0
OMP_NUM_THREADS=1 python3 -B "$probe" --case t16-preprocess trace16 "$PRE" \
    --config "$INPUT"
```

- 两条独立取证命令均通过。保留 command.json、launcher.log、wait.log、exit.json 和输入摘要。再发时按同次启动的 PID 检查回调、超时、wait4 和 ORTE 状态。若 PMPI 链中断、收到信号或子进程非零，另查对应应用路径。不得用自动重试、强制等待、放宽退出判据或复测成功覆盖首次失败。
- T21 原矩阵 30/30 通过。共享该工具的 T61 稀疏海绵用例 12/12 通过，28 个进程均有回调和正常回收记录，各层与全场摘要和同候选未追踪记录一致。独立负例完整读到 9,961,472 字节且摘要一致，启动包装脚本再返回 17，测试正确拒绝。均未启用动网格、湍流或壁面模型。
