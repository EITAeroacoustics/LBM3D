# 二进制 STL 工作树稳定化复审（2026-12-12）

## 范围和基线

- 基线 `8489f3d5fb994428c3f60fc421054e4f1722fb16`；复审对象为当前工作树相对基线的源码、脚本、文档和新增文件。审查时未有暂存改动。
- 生产变更限于前处理的标准二进制 STL 读取及凸体路径；求解器碰撞、AA、Halo、GPU 内核和案例包格式未改。并行 I/O 使用 MPI-IO 按 50 字节面记录分片读取，面片 ID 是文件序号；本次未改变面片路由或求解器块映射。
- 审查期间工作树另有 Re=300 D96 的 `t*=100` 和 `t*=250` 试算脚本与记录。它们是物理诊断，不作为 Re=300 完整验收或本次前处理性能扩展证据。

## 发现和修复

1. **Release 测试断言无效。** `Tests/Preprocess` 的 STL 分片、分布式表面校验、点定位测试使用 `assert`；工作站 CPU 构建的 `CMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG` 使其不执行，`getrusage` 调用也因此被跳过，峰值内存输出不可信。将这三个测试的断言换为 `TestCheck.H` 的常开检查，失败时打印文件、行号和表达式并通过 `MPI_Abort` 让多 rank 测试整体失败。生产代码未增加检查或分支。
2. 上一份审查记录将旧 Release 测试的正常退出写为断言通过，证据不足；已加更正说明。其他先前修复（STL 格式分支的集体判定和实际 FP32 顶点的独立体积基准）保持有效。
3. 新增 Re=300 汇总的本地 `result.json` 与仓库副本逐项相同；原始求解日志、载荷 CSV、两张中心截面、`.pvtp` 和四个 `.vtp` 分片的 SHA256 与汇总相符。用当前 T48 脚本独立读取载荷重算，`t*=80–100` 为 2 个完整周期、状态 `insufficient_cycles`；`t*=130–250` 为 15 个完整周期、状态 `diagnostic_complete`，与仓库周期报告逐项相同。工作站的 `StlSurface.cpp`、T35 和 T48 文件 SHA256 与本地相同。文献所述 `t*=250`／末 120 单位以及另一研究的 400 单位均已核对原文；这些只说明统计窗口选择的依据，不证明本求解器的物理误差达标。

## 验证

- 本地：`python3 -m unittest discover -s Benchmarks/RefinedSphere3D -p 'test_*.py'` 为 85 项、83 通过、2 跳过；`python3 Tools/check_module_boundaries.py`、`Tools/check_style.py --base HEAD`、`git diff --check` 均通过。新增 `TestCheck.H` 另经 `clang-format --dry-run --Werror` 检查。
- GPU 工作站 `hanbo@10.32.2.11`：CPU Release 构建 `/tmp/lbm3d-binary-stl-build-20261212`，AMReX 26.11 MPI/OpenMP，前处理专用、测试钩子关闭。更新测试源码后干净重编译三个受影响目标；`OMP_NUM_THREADS=1` 下分别以 1／2／4 rank 运行分片、表面校验和点定位，全部通过。真实 8192 面二进制球面 STL 的凸体校验以 1／2／4 rank 通过，四 rank 点定位报告最大本地面片副本 3298、进程峰值 40320 KiB。不给分片测试传必需路径的负例以退出码 1 和 `check failed: argc == 2` 结束，证明 Release 检查未被消除。
- 此次测试修复不改变生产数值路径；先前相同 `StlSurface.cpp` 源码的 T33、T34、T61 结果见 [首次审查](binary_stl_convex_stabilization_20261212.md)。本轮未重跑长程球体求解、GPU 位级回归或 SquareDuctScaling，因为求解器及其调度均未变。

## 结论和限制

- 二进制 STL 前处理及本次相关测试的稳定化状态为**已收敛**。Re=300 D96 长程记录的原始数据链可复核，周期诊断完成；完整球体物理验收仍**待验证**，特别是网格、球面和边界敏感性。跨节点共享文件系统吞吐及更大 STL 的逐 rank 内存和负载效率未测，不外推单节点结果。
- 本次复审未修改或清理其他任务的 Re=300 试算数据，未提交或推送。
