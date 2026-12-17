# F5　FW-H 断点续算、换分区和故障恢复

2026-12-16。对应 [V1 断点与失败边界](../../Docs/FWH/FW-H输入与H5输出方案.md#6-断点继续采集和失败边界)和[实施计划](../../Docs/FWH/history/FW-H实施计划.md)。覆盖单机 CUDA/MPI、新算例、独立重采与继续采集。

## 使用

从 [F4 示例](F4_series.md)运行到第 27 粗步后，保留 `package-fwh`、`state_26` 和 `sound-01`。复制 [continue.inputs](../../Examples/FWH/continue.inputs)，按恢复时的 GPU 分配执行预检和求解。

```sh
mpiexec -n 4 lbm3d --check-config continue.inputs
mpiexec -n 4 lbm3d --config continue.inputs
python3 "$LBM3D_SOURCE/Tools/read_fwh.py" sound-02
```

`LBM3D_SOURCE` 指向源码根目录。示例恢复步为 L0 第 26 步，即 L2 第 104 步。原作业虽已写完两卷，断点只授权第一卷。回读输出为 `wake level 2 rows 3584 parts 1 frames 3 sequence_frames 6`。

| 来源 | 可用 L2 步 | 用途 |
| --- | --- | --- |
| sound-01 的 000000 卷 | 102～104 | 断点授权前缀 |
| sound-01 的 000001 卷 | 105～107 | 只属原作业 |
| sound-02 的 000000 卷 | 105～107 | 恢复后实际采集 |

`continue` 要求新目录、组名集合、面名顺序、几何身份、层级、参考量及采样相位满足 [V1 约定](../../Docs/FWH/FW-H输入与H5输出方案.md)。允许改变 rank 数、缓存和卷长。旧目录已迁移时使用 `fwh.parent_directory` 指向直接父段，保持更早祖先与其子段的相对位置。仅当恢复点之前没有缺帧时允许延长上界。无上界不能改为有限上界。

`new` 不打开以前的声学输出，可以在同一案例包内重新选面、设钟。全新序列从严格晚于恢复层步的第一个计划步开始，以后 continue 继承该起点。关闭采集时省略所有 FW-H 求解键。普通断点和仅在 F4 封卷的旧断点均不能作为 continue 的授权来源。

## 写入与验证

1. [Checkpoint](../../Source/Application/Checkpoint.cpp) 在确认实际保存后检查 AA 状态，再要求各组封卷并核对到期帧数。随后写 AA 和小清单，读回比对 FwhSegments，发布 Header，最后发布 Complete。未启用采集时仍写 HDF5 断点 V2。启用时使用 V3，层索引摘要后追加 FwhSegments 的 64 位摘要。Complete 校验 Header，AA 数组和索引沿用原布局。新旧格式的驱动选择一致。
2. [续算适配层](../../Source/Application/FwhRestart.cpp) 维护每组一条记录，包含作业和父段身份、位置、层步、几何与布局、时钟、已发布卷数、当前段首末步、序列起点、累计帧数和末步。参考量和粗步信息全组共享。记录大小随组和面名数量增长。静态几何按固定 1 MiB 文件段分摊摘要。样本在已存在的主机缓存上按作业、卷、帧和文件行计算摘要，保存断点时只归约每组一个整数。
3. 恢复时先校验 AA 头和案例包，再沿子段授权关系核验指定前缀。每段按记录的卷号精确打开，不扫描目录。几何身份固定，布局允许变化。各 rank 用 MPIO 只读打开同一卷，按文件行分摊字段，单批至多 32,768 行。时间轴按块分摊。恢复时按新的 AMReX 映射重建采样计划与写入行段，跳过恢复态，不改动任何旧卷。
4. [独立读取器](../../Tools/read_fwh.py) 从末段 Complete 出发，按父段属性回溯并检查环、分支、面元几何和时间覆盖，将每段按面名及稳定 ID 重排到末段行序。它只依赖声学目录。`Series.count` 和 `parts` 统计末段，`total` 与 `frames()` 覆盖完整授权链。可用 `frames("near")` 读取单面。

### 故障处理

缺少断点 Complete 时回到更早的完整恢复点。声学段自身缺 Complete 时不能单独打开，但子段可以通过有效断点授权使用其已封存前缀。缺失或损坏授权卷时，应先恢复原始数据，或从更早的有效断点恢复。若历史无法恢复，可以用 new 开始独立序列。禁止手工补写完成标记或将其他分支的卷直接拼入。

逐卷身份、数据布局、步号和时间轴错误可定位到文件。对形状正确、数值仍有限的内容改动，求解器根据断点中累计摘要拒绝整个组的授权前缀。摘要不能定位具体损坏行，也不提供密码学认证。独立读取器没有断点摘要，不能替代 continue 时的内容校验。预检与正式继续都会读取授权历史，读量随历史长度增长。若只需重采或普通 AA 恢复，可避免读取旧时序。

## 验证记录

在 GPU 工作站 10.32.2.11 的独立目录 `/home/hanbo/workspace/LBM/runs/fwh5-gv2LtmaF` 按 SHA-256 同步候选源码、构建输入、示例和测试，独立配置 CPU、生产 CUDA 和验证 CUDA。AMReX 26.11，系统 Open MPI，Parallel HDF5 1.14.6，依赖根目录为 `~/workspace/LBM/deps/lbm3d-cpu-eb-20261212/eb-prod-jqdg_51c/hf`。CPU 的 AMReX_DIR 在根目录下的 `unified/amcpu/lib/cmake/AMReX`，CUDA 使用 `deps/amrex/lib/cmake/AMReX`。三个缓存均为 `HDF5_IS_PARALLEL=TRUE`、`LBM_DISTRIBUTION_FP32=ON`，仅 hooks 启用测试钩子。CMake 对 HDF5 C 并行属性发出与 F4 相同的探测警告，已核实实际链接根目录下的 `deps/hdf5/lib/libhdf5.a`，并通过 MPIO 读写和跨分区回读。

```sh
python3 Tests/FWH/check_restart.py cpu/lbm3d_preprocess prod/lbm3d \
  --hooks hooks/lbm3d --gpus 0,1,2,3
```

[测试脚本](check_restart.py)用两进程前处理。生产程序负责正常运行、恢复和预检。故障注入仅在 hooks 中执行。单机实测如下。

| 检查 | 结果 |
| --- | --- |
| L2 双面 1→4 | 六帧全组及单面时间轴正确，独立机器仅复制父、子声学目录可读 |
| 单帧超预算，1→4 | 八张整格或半格面合计 51,725 行，单卡 1 MiB 缓存强制两轮，换四卡重绑后与原作业逐帧一致 |
| 非均匀 TGV，1→4、2→4、4→1 | 以面名、稳定 ID、层步对齐，逐帧 FP64 字节 SHA-256 与连续计算一致。父段文件摘要不变 |
| 进程硬退出 | 2 rank 作业在第 4 步由 I/O rank 执行 `_Exit(86)`。已有第二卷、FwhSegments 和 Header，缺少断点及作业段 Complete。拒绝第 4 步，用第 2 步恢复到 4 rank 后与连续计算一致 |
| 多代与空前缀 | 移动父段并删除其 Complete 和未授权尾卷，跨过稀疏组零帧中间段，第三段读回一致。首样本前的零帧断点可恢复 |
| 独立序列 | 旧声学目录离线时普通 AA 恢复通过，普通 V2 断点可 new，随后 continue 保持独立起点。可更换面和间隔 |
| 窗口与错误路径 | 合法延长通过。拒绝延长导致漏帧、无上界改有限、错分支、改面序、改变参考量或间隔、缺卷、损坏清单、祖先样本、时间及布局身份。独立读取器拒绝父链循环 |

另在本机复制父子两个结果目录，逐项篡改父段帧数、运行身份、布局身份、序列首步、授权卷数、恢复步和父段末步。独立读取器分别拒绝这七种错误。

F4 完整写入矩阵以及 T08、T10、T17、T22、T75、T77（MPIO 一轮）、T82 均通过。T22 首次运行期间验证二进制正在重新链接，进程启动报 PermissionError。链接完成后使用独立输出目录重跑全部 T22 通过。最后一次代码修改将分轮写入摘要的缓存指针改为先减去轮起点再加到指针，避免中间指针越界。上述既有回归在这项修改前执行。该修改只在同时开启 FW-H 及断点时生效，最终构建用 F5 专项矩阵验证。F5 未改动科学场输出、AA 内核、Halo 与层间推进，未重跑 T78～T80、整场扩展和层间物理矩阵。

| 最终构建 | SHA-256 |
| --- | --- |
| cpu/lbm3d_preprocess | `ebd98c69601402aaee34d02a462c73288aa4f7ecc30cb81f512cea888b2d570a` |
| prod/lbm3d | `acdaa9bc30ebe995664f846818472b08a09f3223d8c6a57103b2e05d4f21d1e5` |
| hooks/lbm3d | `0e03effb53558eafe86a21ef40f4d8b3ba428713e407786500b9c196ceedaa20` |

多节点共享存储故障、掉电耐久性、大规模历史回读成本和工程声学精度尚未验收。
