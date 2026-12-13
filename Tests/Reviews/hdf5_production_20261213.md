# Parallel HDF5 生产路径和迁移验证

2026-12-13，HF15～HF22 及 HF23 默认值切换。工作站单机四卡，系统 Open MPI、HDF5 1.14.6、AMReX 26.11，CPU MPI/OpenMP EB2 和 CUDA 架构 70 分开安装。两端使用相同的并行 HDF5。FP32 偏差存储开启，生产测试钩子关闭，T15 和 T62 使用独立开启钩子的构建。未修改 AMReX、D3Q19 输运或 AA 存储。缺少并行 HDF5 的 CPU 安装在配置时拒绝。

工作站独立目录为 `/home/hanbo/workspace/LBM/deps/lbm3d-cpu-eb-20261212/eb-prod-jqdg_51c/hf/unified`。新程序位于 `runtime-hdf5/bin`，旧安装保留。工作树含本轮之前的开发改动。同步按源文件 SHA-256 核对，初始构建使用独立空目录，变更后重编译受影响的目标。日志、构建选项、二进制摘要和源文件清单在本机 `runs/unified`。

## 数据边界

- 案例物理协议仍使用 V4、V7、V9、V10、V17、V20 等原有版本。新建的初态、稀疏强度、流体几何、EB2 反射计划及面片归档使用独立的 `LBM3D_HDF5_1` 存储版本。保留原记录编码。初态和海绵使用 FP64 有效区并检查块边界。变长记录按字节编码。详见[读写规范](../../Source/README.md#并行-hdf5-断点)。
- 按本地块生成偏移，集体读写，空 rank 以空选择参与。索引与边界按 1024 块分批，数据暂存上限 32 MiB，编解码另需单块暂存。写变长记录先统计长度再编码。单块稀疏可视化查询独立打开已关闭的只读 HDF5 文件。整层读取使用 MPIO。场输出保持独立的 XDMF 拓扑、字段和时间布局。
- 老案例包仍可读。原始 STL 的 MPI 分片读取、探针与载荷 CSV、控制文本、按块分区计数 EbWork 均保留。新写包移除 VisMF 和 NFilesIter 写入，旧分片数参数需删除。断点默认 HDF5 MPIO，显式 `mpi_io` 仅留作冻结基线。原始断点继续绑定原案例包，转存时不要换包。

## 单机检查

| 项目 | 结果 |
| --- | --- |
| T15 | 1／2／3／4 卡分布式初始化、逐位对照和非法输入通过。单独破坏 Boxes、Index、Values 均拒绝 |
| T58、T70、T71 | 分区变换、空 rank、非凸多次反射、几何积分、截断、记录校验和写入失败检查通过 |
| T62 | 稀疏、六面和单侧缓冲，跨分区和空缓冲 rank 通过 |
| T67、T80 | 小球球面密度及科学场序列通过。ParaView 6.1.0-RC2 实读 1／2／4 卡和恢复段。第 2 步双卡 HDF5 与四卡 PVTP 的 10544 个面片按坐标展开后密度摘要相同 |
| T34 | 四层 D48 的 0、1、2、10 粗步分别用 1、2、4 卡复跑，12 组通过。每组有效区 19 分量共 162861312 字节 |
| T33、T35 | 四层 D48 运行 10 粗步。另跑双卡 2 粗步，未指定导出格式。ParaView 读回物理时间 0、2、4 和首帧回跳，两个截面各 23336 格、球面 173478 点，六个文件与工作站 SHA-256 相同 |
| T75 | 单层及四层，奇偶步 2→4、2→1、2→2，原始 AA 逐位相同。互转、Subfiling 及缺失分片、损坏和不完整断点检查通过 |
| T77 | 四卡写、两卡读，四层小球单轮冒烟。MPIO、独立 MPI-IO、Subfiling 的恢复摘要相同。独立重跑 MPIO 默认路径也相同。摘要覆盖规范化的状态头、块名和原始数据，不依赖旧格式 |
| 实际旧程序迁移 | 上一套 HF14 程序生成两卡旧包和旧断点。新旧包的 27 个静态块逐字节一致。新程序从原包和第 1 步旧断点四卡恢复至第 2 步，默认写 HDF5。11 个 AA 块与旧程序双卡连续计算及新包单卡连续计算全部一致 |

T70 首次运行沿用了只识别旧索引的 Python 工具，读到零条几何记录。更新独立读取工具后完整复跑。后续将块边界选择也改为分批传输，重新构建生产及测试程序并复测。T80 最终安装版与首轮的 HDF5 容器文件整体哈希存在差异，按 HDF5 对象对照 52 个文件、711 个数据集的路径、类型、形状、原始字节和属性均一致。

安装模板首次与 T80 复跑并发，方管程序在 GPU 0 预分配 24375 MiB 时仅余 7505 MiB，初始化报 OOM。两个作业共用一张卡。保留首次失败记录并将模板验收单独执行，网格、分块、显存分配策略均保持原配置。复跑前四卡各占用 5 MiB。TGV 第 10、11 步和方管第 400 步在 1、2、4 卡下均逐位通过，方管 HDF5 的 1024 个单元按坐标与独立 CSV 逐值一致。安装包外部 CTest 通过 CPU 2/2、CUDA 10/10。代码风格、模块边界和差异检查通过，Python 单测 128 项中通过 126 项、跳过 2 项。

## 复现

在工作站构建目录下运行，需安装 h5py 和 NumPy。下列输出目录须为新目录。

```sh
export OMP_NUM_THREADS=2 LBM_GPU_MAP=0,1,2,3
p=$PWD/cpu/lbm3d_preprocess
s=$PWD/gpu/lbm3d
python3 src/Tests/Preprocess/T70_eb_package.py cpu
python3 src/Tests/Preprocess/T71_eb_gpu.py cpu gpu
python3 src/Benchmarks/TGV3D/T15_case_package.py "$p" "$PWD/hooks/lbm3d" t15
python3 src/Benchmarks/Sphere3D/T62_sparse_sponge.py "$p" "$PWD/hooks/lbm3d" t62
python3 src/Benchmarks/RefinedSphere3D/T58_fluid_routing.py "$p"
python3 src/Tests/IBM/T67_surfel_vertex_density.py "$p" "$s" "$PWD/t67"
python3 src/Tests/Core/T80_scientific_series.py "$s" t67/package series
pvpython src/Tests/Core/read_series_paraview.py series t67/package
python3 src/Tests/Core/T75_checkpoint.py "$p" "$s" --legacy-conversion --subfiling
python3 src/Tests/Core/T77_checkpoint_io.py "$s" t67/package t77 --nu 0.02 --repeats 1 --legacy --subfiling
python3 src/Benchmarks/RefinedSphere3D/T33_sparse_sphere.py "$p" "$s" "$PWD/t33" --gpu-devices 0,1,2,3 --steps 10
python3 src/Benchmarks/RefinedSphere3D/T35_re250_sparse.py "$s" "$PWD/t33/inputs" "$PWD/t35" --steps 2 --ranks 2 --gpu-devices 0,1 --metrics-interval 1 --export-surfel-density --export-center-plane --export-interval 1
pvpython src/Tests/Core/read_series_paraview.py t35
python3 src/Benchmarks/RefinedSphere3D/T34_sparse_sphere_bits.py "$PWD/gpu/lbm3d_refined_surfel_contract" "$PWD/t33/inputs" "$PWD/t34"
python3 src/Tests/Core/installed_cases.py "$PWD/runtime-hdf5/bin/lbm3d_preprocess" "$PWD/runtime-hdf5/bin/lbm3d" runtime-hdf5/share/lbm3d
```

## HF07 验收结论

2026-12-13 按用户决定以单机多 rank 验收，HF07 已通过。复核 T77 三后端对照与最终 MPIO 独立复跑的四条记录，均为单机 4 rank 写、2 rank 读，11 个逻辑块，读写端均记录各 rank 峰值 RSS。恢复摘要均为 `5606e700b7a0bdb7019ad950e05da7740c97884368c4f6753cb66194bde538ec`。T75 另覆盖单层和四层 2→4、2→1、2→2 的逐位恢复。

[归档实现](../../Source/CaseIO/Hdf5Archive.cpp)使用 AMReX 的 MPI 通信域，按 rank 计算写入偏移，按全局块号定位数据。无需为 HF07 新增节点分支。跨节点部署仍要求各 rank 访问同一共享路径。未实测多节点吞吐、扩展效率或故障持久性。

## 退役条件

多节点测试不再是 HF24 的前置条件。存量转存仅验证了测试样本，未批量改写用户数据。待完成历史断点清单、逐项恢复和迁移核验后退役独立写入，最后移除旧读入。
