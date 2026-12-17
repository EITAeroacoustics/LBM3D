# F2 固定可渗透面预检、写包与预览

2026-12-16 在单机 CPU 验证。沿用[冻结输入与 H5 V1](../../Docs/FWH/FW-H输入与H5输出方案.md)。本阶段交付 `lbm3d_preprocess` 的完整面定义入口、案例包清单和独立回读验证，求解器的采样计划与时序数据留待后续阶段。

## 用户入口

从新目录运行以下命令。将 `REPO` 和 `CPU_BUILD` 分别设为仓库和 CPU 构建目录的绝对路径。

```sh
cp "$REPO/Examples/FWH/preprocess.inputs" .
mpiexec -n 4 "$CPU_BUILD/lbm3d_preprocess" --check-config preprocess.inputs
mpiexec -n 4 "$CPU_BUILD/lbm3d_preprocess" --config preprocess.inputs
mpiexec -n 2 "$CPU_BUILD/lbm3d_fwh_package_contract" package-fwh
```

最后一行是开发测试入口。生产使用只需前两条 MPI 命令。预检不创建案例包。正式运行成功后，打开 `package-fwh/Fwh/Geometry.xdmf`。每个命名面有一个多边形网格和一个质心点集。按面名及 `surfel_id` 关联面积、外法向、层号和分面号。XDMF 以相对路径引用同目录 `Geometry.h5`。

[示例](../../Examples/FWH/preprocess.inputs)包含三级固定加密。五张面均位于 L2，共 9,504 个面元。两个长方体的低端 x 从 32.05 对齐到 32。圆柱端盖从 31.95、38.05 对齐到 32、38。自定义椭球保留表达式，直接使用半格切割。

| 名称 | 类型 | 面元 | 共享顶点 |
| --- | --- | ---: | ---: |
| ball | 球体 | 776 | 774 |
| far | 长方体 | 2,048 | 2,050 |
| near | 长方体 | 1,536 | 1,538 |
| oval | 隐函数 | 3,584 | 3,582 |
| tube | 轴向圆柱 | 1,560 | 1,558 |

## 数据流与边界

1. [预检](../../Source/Preprocess/FwhPreflight.cpp)使用最终裁块后的有效块并集。内置平面对齐时逐面检查矩形或圆盘足迹，按新位置复查层集合，循环歧义拒绝。球与隐函数从最细候选层向下搜索。隐函数另外扫描未被细层覆盖的粗层，防止遗漏另一分量。按实际切割格、顶点接触范围和子层覆盖检查面片。面内部可有更细层。
2. [三线性模板](../../Source/Case/FwhStencil.H)基于所在流场层格心。消除整数附近的舍入误差，核对 1、2、4 或 8 个非零权重的正性、和及坐标一阶矩。各源格分别检查覆盖、缺格和吸收区。真实固壁沿用 EB2 显式固体及切格记录，跨分区去重查询。接触检查以格为单位，面片顶点接触非规则格也保守拒绝。自定义面仍受 [F1 分辨率限制](F1_geometry.md)。
3. [排布](../../Source/Preprocess/FwhLayout.cpp)在相邻块之间传递共享点最小关联面元及最终顶点行号。每个参与块提供四个整数，分别为块号和面元、顶点、引用数量。各进程按块号排序稀疏目录并求前缀和，不汇集完整几何。面元按块号、面元 ID 排序，顶点按最小关联面元所属块、顶点 ID 排序。单面身份用 64 位逐环散列异或归约，写为 16 位小写十六进制，仅供一致性检查。
4. [写入器](../../Source/Preprocess/FwhPackage.cpp)逐面创建数据集，MPIO 集合写入连续或多段行区间。空进程参与空选择。预览独有的混合多边形索引和外法向在面组的 `preview/` 下。关闭 H5 并成功写出 XDMF 后才允许发布 Header 和 Complete。失败可能留下不完整目录，缺少 Complete 的包不得使用。

## 外层案例包版本

带积分面时，Complete 和 Header 首行均为 `LBM3D_CASE_V21`。Header 第二行是 `Fwh/Geometry.h5 1 dimensionless N`。后续 N 行按 ASCII 面名升序保存 `name level surfel_count surface_id`，其后是含原版本行的完整基础 Header。读包保留基础版本语义，V20 的真实固壁标记独立于 FW-H 清单。省略全部 FW-H 键时沿用原包版本，不创建 Fwh 目录。H5 内部布局版本仍为 1。

## 回归验证

```sh
cmake --build "$CPU_BUILD" --target lbm3d_preprocess lbm3d_fwh_geometry_contract lbm3d_fwh_package_contract lbm3d_eb_package_contract
python3 Tests/FWH/check_geometry.py "$CPU_BUILD/lbm3d_fwh_geometry_contract" --threads 2
python3 Tests/FWH/check_package.py "$CPU_BUILD" --pvpython "$PVPYTHON"
python3 Tests/Preprocess/T70_eb_package.py "$CPU_BUILD"
```

本机使用 AMReX 26.11 三维双精度 EB2、MPI/OpenMP、MPICH 5.0.2、并行 HDF5 1.14.6、Apple Clang 21，关闭测试钩子。以下为本次证据。

- [生产流程](check_package.py)与[跨分区读者](package.cpp)通过。四类面两档切割共 51,725 个面元，1 写 4 读、2 写 1 读、4 写 2 读。相同分块下所有数据集内容逐字节一致。独立核对顶点归属、边配对、有向面积、编号、层号、父格和模板。改动质心或清单布局版本后拒绝。
- V10 基础包同包覆盖 L0、L1、L2，含包围更细层的闭合面，4 写 2 读。验证 L2 层界、跨层、曲面非零支撑越界、局部搜索盒外取值及跨层分离分量。独立模板样本 (28.0625,24.125,24.125) 的源格 (111,96,96) 权重为 0.25。
- V20 基础包用真实 STL 球体，4 写 1 读。包围球体、上游、尾迹和半格隐函数均通过。相交球、面在固壁之外但支撑落入切格的球、L0 吸收源格均拒绝。普通无采样 V4 包不变。
- [ParaView 实读](check_preview.py)使用 6.1.0-RC2 的 pvpython，分别读取 8、7、6 对网格与点集，逐行核对 ID、面积、法向、层号及分面编号。另将四类面与真实 STL 球、L0 和 L1 外框叠加检查位置。离屏渲染时可选 OpenVKL CPU 插件有加载告警，常规几何渲染成功。
- T70 的 V20 写读、损坏与失败拒绝测试通过。本机默认 MPICH 在限文件大小时先受共享内存文件限制，缩小队列后默认 ROMIO 写入在错误注入时等待。复测用 `MPIR_CVAR_CH4_SHM_POSIX_IQUEUE_NUM_CELLS=4`，`ROMIO_HINTS` 指向两行内容为 `romio_cb_write enable` 和 `cb_nodes 1` 的临时文件。另对 FW-H 两进程矩阵写入施加 2 MiB 文件上限，在 centroid 数据集触发 HDF5 错误，两进程退出，未发布 Complete。这些参数只用于本机故障注入，未写入生产默认设置。

本次未运行 CUDA 求解回归、GPU 采样、多节点共享存储扩展或声学物理验收。默认 ROMIO 在强制文件上限下的失败返回仍需在目标环境验证。
