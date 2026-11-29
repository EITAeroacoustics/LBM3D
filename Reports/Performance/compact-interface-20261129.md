# D3Q19 紧凑界面通信回归（2026-11-29）

## 首轮实现记录（下方“后续精简”说明当前实现）

设计参考 [PyFR 的界面数据打包与发送](https://github.com/PyFR/PyFR/blob/develop/pyfr/solvers/baseadvec/system.py)，按 LBM3D 的 D3Q19 pull 流移确定传输分量。AMReX `getFB(IntVect(1), periodicity)` 仍提供 FAB 交叠与进程标签；`DirectionalHalo` 只打包跨界流移读取的分量。非周期双缓冲的物理边界公式要读取旧时刻镜像单元的全部 19 个分量，因此另用同一通信器只同步与物理边界面相交的源单元，再调用 `PhysBCFunct`。这替代了该路径原先的完整分布函数 `FillPatchSingleLevel`。

在 4 张 V100 的 8×32×32 方管、16 个 FAB 上，rank 0 启动日志给出的发送值数如下；分母是完整 19 分量一层 ghost 的相应标签值数。这是通信量计数，不是运行时间加速比。

| 几何 | 旧时刻边界源 | 碰撞后流移 |
| --- | ---: | ---: |
| x 周期，y/z 物理边界 | 380 / 7030 | 1384 / 7030 |
| x/y/z 均为物理边界 | 1634 / 5624 | 1320 / 5624 |

在隔离源码副本与 CUDA/AMReX 26.11 环境中验证；本地与工作站的 91 个源码文件 SHA-256 一致。`mixed`、`mixed_user1`、`nonperiodic` 的单卡摘要各 23 项，与修改前逐项完全一致。`user_1` 与全非周期边界的 2 卡、4 卡摘要各 23 项，也与原日志完全一致。混合周期的 2 卡摘要与单卡完全一致；4 卡各字段指纹一致，3 项浮点归约的末位不同。示例方管 `ext_dir` 在 `max_step=10` 下的 23 项摘要与原日志完全一致。AA TGV 快速回归的精度、偶步、奇步检查均通过；偶步与奇步的 1/2/4 卡日志各 24 条字段及指标记录与修改前逐字一致。测试只写标量日志和紧凑字段摘要。

工作站记录位于 `/home/hanbo/workspace/LBM/deps/lbm3d-review-20261129.OaQC6S/runs/compact-interface-*`；版本化复跑输入见 [`Benchmarks/DirectionalHalo/`](../../Benchmarks/DirectionalHalo/) 与 [`Benchmarks/TGV3D/`](../../Benchmarks/TGV3D/)。

## 后续精简：仅保留无滑移和周期边界

旧时刻物理边界源通信用于已移除的非无滑移边界，现已删除。半格反弹从碰撞后的相邻有效单元直接生成物理边界 ghost。`DirectionalHalo` 的每个分段只含一个 D3Q19 分量，并裁剪到该分量实际读取的区域。MPI 缓冲区仍只发送 FP64 分布函数值；方向、面法向和分段元数据由双方依据 AMReX 标签与固定速度集自行确定。

| 模式 | 读取或写入的区域 | MPI 传输方向 |
| --- | --- | --- |
| 双缓冲 pull | 有效区平移 `-c[q]` 后与 ghost 标签相交 | 源有效单元 → 目标 ghost |
| AA 偶步 | 有效区平移 `+c[q]` 后与 ghost 标签相交 | 源有效单元 → 目标 ghost |
| AA 奇步 | 使用同一 AA 分段 | 目标 ghost → 源有效单元 |

三种步骤共用一套分段、GPU 打包与 MPI 发送代码；`Pull` 和 `AA` 只标记所需方向及 AA 奇步反向散布的语义。D3Q19 平面界面最多需要每格 5 个分量，棱界面最多 1 个，角界面无需分量。界面末端未被流移读取的切向条带也被裁掉。

8×32×32 方管、16 个 FAB 的两卡 rank 0：混合周期/无滑移边界的 pull 发送值由 1392 降为 1264（完整一层 19 分量标签计数 7220），全无滑移由 1328 降为 1200（分母 5776）。两种几何各 23 项字段指纹在 1/2/4 卡之间一致，质量终值约为 8192。工作站记录位于 `runs/corelbm-minimal-halo-noslip`。

AA 的 `quick_precision`、`compact_even`、`compact_odd` 均通过；偶步与奇步 1/2/4 卡的字段摘要和在线指标与本次精简前逐项相同，rank 0 两卡发送值均为 163840。工作站记录位于 `runs/corelbm-minimal-halo-aa`，对照为 `runs/corelbm-metrics-extract-aa`。这些计数是传输的数值个数，不能直接作为运行时间加速比。

全周期双缓冲 pull 另以 64³ TGV、10 步、32³ FAB 在 1/2 卡验证。23 项字段的指纹逐项一致，浮点归约的最大绝对差为 `4.44e-16`；两卡 rank 0 发送 40960 个值，完整标签相当于 175712 个值。记录位于 `runs/corelbm-minimal-halo-pull-periodic`，没有写入全场输出。

## 正向填充与 AA 反向散布共用传输流程

`DirectionalHalo::Fill` 与 `ScatterAA` 保留表达存储访问语义的入口，内部共用 `Exchange` 的 MPI 收发、GPU 打包、主机暂存和同步流程。正反向只交换收发标签与缓冲区的角色。MPI 网格交界面不读取无滑移条件；`getFB` 仅用几何周期性确定网格交叠与周期映射，半格反弹在 `AdvanceTwoBufferAtLevel` 调用 halo 后单独填充物理域 ghost。

工作站 CUDA 构建通过。AA `quick_precision`、`compact_even`、`compact_odd` 通过；奇偶步的 1/2/4 卡字段摘要及在线指标与合并前逐项相同。两种无滑移方管的 1/2/4 卡各 23 项字段摘要也与合并前完全相同；全周期双缓冲 pull 的两卡 23 项字段摘要与合并前完全相同。日志分别位于 `runs/corelbm-unified-exchange-aa`、`runs/corelbm-unified-exchange-noslip`、`runs/corelbm-unified-exchange-pull-periodic`；所有测试关闭全场输出。
