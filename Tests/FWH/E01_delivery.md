# E0、E1 归档发布与后处理工作区验证

2026-12-17。本地工作站，最多使用 GPU 2、3。以 [U3 后审查](U_review.md) 为基线，[候选清单](E01_candidate.sha256)记录本轮源码、输入与测试。Release 全新构建，CPU AMReX 路径后缀 hf/unified/amcpu、CUDA 为 hf/deps/amrex，系统 Open MPI、Parallel HDF5、FP32 分布函数存储、测试钩子关闭。无新增用户键，采样包、AA 断点与科学结果 HDF5 格式不变。

## E0

- [FwhRestart.cpp](../../Source/Application/FwhRestart.cpp) 在相位乘加前检查段首层步的可表示上界，并核对授权序列起点。即便窗口已经结束，读者仍会推导该步。起点 1、恢复步 2、间隔 2⁵³−1 时，new 空段和 continue 仅继承历史的段都能由 Python 与 MPI 完整回读。间隔再增 1，两个模式的预检及正式启动均拒绝，未创建子段。没有截断或调整用户时钟。
- [check_restart](check_restart.py) 轻量矩阵通过，覆盖 L2 原相位、单卡与双卡双向重绑、部分覆盖、父段搬迁、祖先损坏、零前缀、到期窗口和延长漏帧。[check_integrity](check_integrity.py) V3 双读者故障注入和 [check_versions](check_versions.py) V1/V2 历史序列通过。
- [Post.cpp](../../Acoustics/Post.cpp) 新增目标名和临时名的目录项检查以及父目录写入与搜索权限检查。排他创建与硬链接发布仍为最终约束。预检不能保证文件系统支持发布时的全部操作。--verify 不要求结果文件。
- [check_post_resources](check_post_resources.py) 覆盖四种面、内存、磁盘、普通占位文件、两个名字的悬空链接及不可写目录。利用 Linux 容量测试替身在路径预检后、发布前独占创建空结果文件，程序未覆盖抢占者文件，保留未发布的临时文件并报告路径。测试结束后清理两者。

## E1

- [时间轴](../../Acoustics/Series.cpp) 每卷只打开两列各一次。按进程分片后每轮最多 4096 个步号与时间，尾轮空进程使用空选区。摘要使用卷内绝对行号。预检、整组校验和正式积分共用同一路径。
- [工作区估算](../../Acoustics/Resources.cpp) 取点表解析、几何重排、读轴和积分阶段并发数组的最大值。读轴阶段计入已有样本及历史容量。大批跟随短批时将向量增长约束在批长与差分历史之和内。CSV 先检查文件长度与 MPI 计数，根进程读取后按非空行数、最长行、ID 和去重索引估算，再广播及预留内存。设置上限时才执行用户预算拒绝。估算不等于 RSS 限制，库内存、分配器和其他运行开销要另留余量。
- [check_axis_budget](check_axis_budget.py) 在 2 MiB 下，超过上限的原文及解码估算超限的 12000 点表在三种模式中均提前失败。相同 12000 点表在 4 MiB 下双进程校验单帧卷通过。六面元立方体、批长 32、单点，65536 和 150000 帧结构预检均报告 axis_bytes=65536、peak_rank_bytes=72376。长卷只写两列时间轴和样本结构，未填充长卷样本。
- 复测 U 审查中的 150000 帧 V1 near 稀疏案例，单进程、2 MiB、批长 1，原需 2400000 B 的时间轴降为 65536 B。预检通过，整组校验成功读完时间轴并按预期拒绝未填充的零密度样本。该稀疏档不作为完整回读通过的证据。
- 完整 V3 立方体卷含 8193 帧，两个进程分别持有 4097 和 4096 行，最后一轮只有一个进程还有一行。Python 独立生成轴和样本摘要并完整回读。单、双进程预检、--verify、计算通过，篡改卷内第 4096 行时间被准确定位。另用本次修改前的 U3 声学源码在工作站编译对照程序，两个接收点 (3,4,5)、(6,7,8)，批长 64，双进程 central4 时域 8 个数据集、频格 0/1/13 的频域 16 个数据集及点位 ID 在修改前后逐字节一致。

|对照工况|原工作区 B|新工作区 B|原逐进程峰值 RSS KiB|新逐进程峰值 RSS KiB|
|---|---:|---:|---|---|
|8193 帧时域|15952|75016|34944 / 35340|34444 / 35392|
|8193 帧频域|13128|72584|34892 / 35840|34048 / 35340|
|150000 帧立方体结构预检，单进程|25608|78920|32704|30912|

原估算遗漏读轴数组。RSS 由 /usr/bin/time 按进程采集，单次小样本只用于核查量级，不作为吞吐或峰值节省比例的证据。

## 复测入口

从源码根目录运行，RUNTIME/bin 指向三个生产程序。按工作站实际空闲设备调整 GPU 编号。以下命令依次执行。

```bash
export CUDA_VISIBLE_DEVICES=2,3 LBM_GPU_MAP=2,3 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/Tests/FWH:$PWD/Tools:$PYTHONPATH"
bin="$RUNTIME/bin"
python3 Tests/FWH/check_restart.py "$bin/lbm3d_preprocess" "$bin/lbm3d" --light --gpus 2,3
python3 Tests/FWH/check_integrity.py --preprocess "$bin/lbm3d_preprocess" --solver "$bin/lbm3d" --post "$bin/lbm3d_post"
python3 Tests/FWH/check_post_resources.py "$RUNTIME"
python3 Tests/FWH/check_axis_budget.py --post "$bin/lbm3d_post"
python3 Tests/FWH/check_versions.py --post "$bin/lbm3d_post"
```

clang-format、Ruff 与模块边界检查通过。未重跑旧版可执行文件断点迁移、测试钩子强制中断、四卡、多节点存储、扩展性及物理验收。
