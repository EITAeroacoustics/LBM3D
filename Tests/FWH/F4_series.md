# F4　固定可渗透面积分面的 Parallel HDF5 时序

2026-12-16，单机 CUDA/MPI。对应 [V1 文件契约](../../Docs/FWH/FW-H输入与H5输出方案.md)、[写入方案](../../Docs/FWH/FW-H并行H5写入方案.md)和[实施计划](../../Docs/FWH/history/FW-H实施计划.md)。仅覆盖从初态开始的采集。后处理自行计算声学积分。

## 使用与独立回读

在空工作目录复制 [preprocess.inputs](../../Examples/FWH/preprocess.inputs) 和 [run.inputs](../../Examples/FWH/run.inputs)。按实际作业环境绑定每个求解 rank 的 GPU。下面给出前处理用两个进程、求解用四个进程的例子。

```sh
mpiexec -n 2 lbm3d_preprocess --check-config preprocess.inputs
mpiexec -n 2 lbm3d_preprocess --config preprocess.inputs
mpiexec -n 4 lbm3d --check-config run.inputs
mpiexec -n 4 lbm3d --config run.inputs
python3 "$LBM3D_SOURCE/Tools/read_fwh.py" sound-01
```

其中 `LBM3D_SOURCE` 指向源码根目录。[独立读取器](../../Tools/read_fwh.py)只依赖 Python、NumPy 和 h5py。可将结果目录单独移到其他机器。命令行检查全部组和全部帧。按面读取可将 Tools 加入 Python 搜索路径，遍历所需的行段。

```python
from read_fwh import Series

wake = Series("sound-01", "wake")
for step, time, values in wake.frames("near"):
    print(step, time, values.shape, values[:, 0].mean())
```

先验证根清单、静态拓扑、面内有向边配对、面积、身份、层号与时钟。再按清单逐卷验证字段顺序、I64 步轴、FP64 时间轴和样本布局。几何检查按面在主机内完成，时序按帧取值。若需确认全部卷有效，必须遍历到结束。只检查结构与数值不变量，不能检出所有仍符合物理范围的位翻转。

## 写入与发布

- [启动与预算](../../Source/Application/FwhOutput.cpp)按实际 AMReX 分区生成每面行段，重排稳定 ID 和连接索引。每组写一份 geometry.h5。静态拓扑随后释放。逐层源格通信暂存与设备计划另计，`fwh.buffer_mib` 只限制每 rank 的场量写缓存。
- [写入器](../../Source/Application/FwhSeries.cpp)以 MPIO 写 `samples[帧,面元,4]`，分量依次为 rho、ux、uy、uz。按组内峰值行数定批，最多 64 帧。单帧超预算时各 rank 同步分轮，同一帧只扩展一次，空选仍参与。封卷后两条时间轴与场量长度一致。
- 达到卷长、采样窗结束、实际保存断点或求解结束时封卷。检查长度、集体刷新并关闭成功后，同目录硬链接无覆盖发布，再移除临时名。所有组通过帧数检查后才发布根 Complete。缺失清单的目录、未列入前缀的卷和 .partial 文件均不用于拼接。
- `FWH_LOCAL_PLAN` 的源格和权重按层统计，组间共享源格只计一次。`FWH_GROUP` 的分卷估计计入周期断点。预算估计含块填充和两条时间轴，不含几何、元数据和文件系统开销。只有墙钟限制时按每组千帧估计。提前停机以实际清单为准。
- `FWH_TIME` 和 `FWH_PART` 报告各阶段最慢 rank 耗时。各类 modes 按 HDF5 枚举 0 至 4 累加各 rank 调用次数，cause 按位或。示例首卷实测场量为 `0,0,4,0,0`，时间轴为 `0,0,0,0,2`，空选为 `0,0,0,0,6`，降级原因均为 0。三类计数分别对应分块集体写、连续集体写及无数据参与者。

## 工作站复现

在独立目录按 SHA-256 核对源码、构建文件、测试和示例，分别新建 cpu、prod 和 hooks 构建。工作站 10.32.2.11，系统 Open MPI，AMReX 26.11，Parallel HDF5 1.14.6，FP32 偏差存储，FP64 采样。三个缓存均为 `LBM_DISTRIBUTION_FP32=ON`、`HDF5_IS_PARALLEL=TRUE`。仅 hooks 的 `LBM_ENABLE_TEST_HOOKS=ON`。依赖根目录为 `~/workspace/LBM/deps/lbm3d-cpu-eb-20261212/eb-prod-jqdg_51c/hf`。CPU 和 CUDA 的 AMReX_DIR 分别为根目录下 `unified/amcpu/lib/cmake/AMReX` 和 `deps/amrex/lib/cmake/AMReX`。CMake 探测 HDF5 时报告并行属性不一致，构建显式指定 `deps/hdf5/lib/libhdf5.a`，实际 MPIO 调用和写后回读均已验证。

```sh
python3 Tests/FWH/check_series.py cpu/lbm3d_preprocess prod/lbm3d \
  prod/lbm3d_fwh_sampling_contract --hooks hooks/lbm3d --gpus 0,1,2,3
```

[回归脚本](check_series.py)使用两进程写包。主测试使用关闭测试钩子的程序，单 rank 故障注入使用验证程序。混合面为非均匀 TGV 初态，四种面型各含整格和半格版本，重复三组，共 24 张面。每帧 155,175 行，净载荷 4,965,600 字节，时间步 0 至 4。按面名和稳定 ID 对齐，逐帧 SHA-256 在以下配置间一致，按面元计算的位模式校验值与单卡 F3 内存接收器一致。几何字段和按稳定顶点编号还原的环与 V21 包逐字节一致。

| rank 数 | 每 rank 预算 MiB | 峰值行数 | 峰值 / 平均 | 批帧数 | 每批轮数 | 每卷上限 | 实际卷数 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 64 | 155175 | 1.000 | 3 | 1 | 3 | 2 |
| 2 | 1 | 78543 | 1.012 | 1 | 3 | 2 | 3 |
| 4 | 1 | 39849 | 1.027 | 1 | 2 | 3 | 2 |
| 4 | 64 | 39849 | 1.027 | 5 | 1 | 5 | 1 |

- 四卡双面示例共 3,584 行。L0 第 26 步实际保存 AA 断点，两卷依次为 L2 第 102～104、105～107 步。没有补写 108。独立机器读回六帧，单面 near 每帧 1,536 行。
- 四层独立组在 1、2、4 卡回读并核对 F3 接收器。另测三个空 rank、一个零帧组、窗口尾批、非法路径及缺少闭域参考量。
- 在 rank 1 的集合写返回后注入本地错误。所有进程退出，失败卷保留临时名，未发布正式卷和根 Complete。篡改时间轴、布局身份、稳定面元编号及删除清单均被独立读取器拒绝。

- 固定 EB2 球体、开放边界与海绵层组合采用包内参考量。两卡采三帧，显式限制每卷一帧，得到三卷。
- 用示例包另做四卡生产程序检查。删除断点设置，将停止条件分别改成零粗步和仅墙钟 1e-9 秒。两种情况均在窗口前结束，静态几何和 Complete 可读，零帧零卷。零步运行预算为零，墙钟模式按千帧估计。
- 另在几何已发布后、第一卷关闭前分别独占创建目标卷名和 `Complete.partial`，写入哨兵文本。两次均非零退出，哨兵未变，未生成 Complete。前者保留临时卷，后者保留已封存的正式卷。
- 四卡示例峰值为每 rank 1,536 行，峰均比 1.714。层计划共 4,272 个源格、7,168 个权重和 1,000 条远端记录。峰值场量缓存 3,145,728 字节，层计划设备和通信锁页分别为 267,012 与 24,068 字节。六帧净数据 688,128 字节，另有 96 字节时间轴。以上为计划用量，不含求解器和 HDF5 内部开销。

## 回归与候选

F2 写包、F3 内存采样、T08、T10、T17、T22、T75、T77（MPIO 一轮）、T78、T79、T80、T82 通过。T78～T80 使用本机 ParaView 6.1.0-RC2 回读。常规路径回归与 FW-H 输出分开执行。收尾修改了预检报告、发布清理及启动检查顺序，最终程序重跑了 F4 全矩阵。没有重做完整的既有测试矩阵。

| 工作站程序 | SHA-256 |
| --- | --- |
| cpu/lbm3d_preprocess | `d9b8dca07823a5ce3ac90855c1f825567559dafcf42437d379c06ceb67839181` |
| prod/lbm3d | `39370fc66f670cb87a2a7c7a51de43bdbbab167140f1c0b52b832fd9ebafeded` |
| hooks/lbm3d | `626e2c411fdcdefe4a1a025b50ef6680ca88f0c945a5b8ccd7178d03a80fb410` |

## 边界

本阶段只在保存断点前封卷。断点没有 FwhSegments 授权记录，启用 FW-H 时拒绝 restart.path、fwh.restart_mode 和 fwh.parent_directory。跨作业继续、父链核验、硬中断及故障恢复留待 F5。未做多节点共享存储、掉电耐久性、独占吞吐和声学精度验收。
