# U3 断点配置继承与父段授权

## 运行约定

见[最小续算配置](../../Examples/FWH/continue.inputs)和[迁移说明](../../Examples/FWH/README.md#从已授权断点继续)。从 AA 断点恢复时，省略 FW-H 设置即关闭采集。继续采集必须选择 continue 或 new，并使用新输出目录。

|输入|continue 行为|
|---|---|
|组、面序、参考量、起点、采样间隔|按完整 AA 断点的 FwhSegments 继承所有组。显式值用于核对。未写某一组仍保留该组，显式零起点与省略起点含义不同|
|结束步|省略即沿用原值。有限上限只能显式延长，延长后若恢复步及以前缺少计划帧则拒绝。旧作业依赖省略结束步解除有限窗口时须调整配置|
|批长、卷长、联合预算|只认当前作业的显式值，其余按 U2 重新规划。可单独覆盖一组|
|搬迁|parent_directory 只能指定直接父段位置，不改变授权内容。祖先按相对路径查找|
|后处理|按末段的已授权父链回读，观测点 CSV 仍必填|

## 数据流与边界

1. 预检与运行共用 Checkpoint::AuthorizedSegments 的完整性校验。Output::Bind 在建采样计划前解析一次小型描述，检查 L0 步、时间尺度、参考量、组、面名和层步换算。保留原始时钟相位，累计帧数从实际序列起点计算，支持 new 之后继续。
2. 以当前包和实际分区重建层、路由及几何标识。Restore 复核授权层和几何。逐祖先核对身份、参考量、时间尺度、窗口、前缀长度及链接，按原有分布式路径校验已授权卷的时间轴、封印和历史摘要。即使本段没有帧，仍检查几何与参考量。
3. 只有验证成功后才可创建新段。父段的 Complete 不决定授权长度，断点后多写的卷可缺失。预检仍会读授权历史，成本随授权数据量增长。校验面向错配和意外损坏，未引入密码学签名。AA、采样 HDF5 和 FwhSegments 的写入格式保持不变。

## 复测

本地 GPU 工作站，Release，FP32 分布函数存储，测试钩子关闭。CPU 前处理使用 hf/unified/amcpu，CUDA 求解使用 hf/deps/amrex。均通过系统 Open MPI 和 Parallel HDF5 构建。以下从源码根目录执行，PRE、SOLVER、POST、LIFECYCLE 分别指向四个构建产物，TMP 指向可写临时目录。按实际设备调整卡号。

```bash
export CUDA_VISIBLE_DEVICES=2,3 LBM_GPU_MAP=2,3 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/Tests/FWH:$PWD/Tools:$PYTHONPATH"
python3 Tests/Core/T10_lifecycle_contract.py "$LIFECYCLE" "$TMP/t10" --gpu 2 --second-gpu 3 --mpi-options="--bind-to none"
python3 Tests/FWH/check_restart.py "$PRE" "$SOLVER" --light --gpus 2,3
args=(--preprocess "$PRE" --solver "$SOLVER" --post "$POST")
python3 Tests/FWH/check_auto_buffers.py "${args[@]}"
python3 Tests/FWH/check_integrity.py "${args[@]}"
```

## 工作站结果

- T10 的 34 项运行控制检查通过。clang-format、Ruff 和模块边界检查通过。
- check_restart 轻量矩阵通过。示例从 L0 第 26 步恢复，L2 授权 100～104，新增 105～108。显式零起点被拒绝。32³ TGV 单卡转双卡及双卡转单卡，按稳定面元编号重排后逐帧比对层步、时间与样本字节摘要，和连续运行相同。父段文件摘要未变。
- 双组配置可只覆盖一组的批长和卷长。搬迁直接父段、移除未授权尾卷及父段 Complete 后正常续算。稀疏组中间段无帧、首次采样尚未到达、有限窗口到期不新增、显式无漏帧延长、普通 AA 恢复及 new 后再 continue 均通过。
- 错误分支、未知组、起点／面序／间隔／参考量冲突、缩窗、漏帧延长、断点描述损坏、缺失授权卷、祖先参考密度／样本／时间轴／布局被改写均被拒绝，失败预检未发布子段。
- check_auto_buffers 通过。32³ 双组 16 帧，单卡写断点、双卡继承，子段只指定联合预算与一组卷长。按稳定编号重排后的样本与显式、自动连续基线相同。两个组分别通过 lbm3d_post --verify。1 MiB 上限下双卡自动批长为每组 8 帧，最忙进程写缓存 996352 B。
- check_integrity 的 V3 双读者错误注入通过，覆盖断链、错时、非有限速度、行交换、几何、环和溢出。未复测 V2 旧可执行文件迁移、测试钩子强制中断、四卡、多节点及物理精度。CMake 探测 HDF5 C 包装器时有并行属性警告，核实两套缓存 HDF5_IS_PARALLEL=TRUE、链接目标为 hf/deps/hdf5/lib/libhdf5.a，求解器包含 H5Pset_fapl_mpio，双进程实际读写通过。

[候选清单](U3_candidate.sha256)包含本轮修改与构建、测试输入。
