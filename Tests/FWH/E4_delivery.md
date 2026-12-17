# FW-H E4 工程交付复核

2026-12-17，codex/lbm3d-current。本地工作站，GPU 2、3 串行安排各组 GPU 测试，单项最多两卡。范围为固定可渗透面采集、续算与三维时域和频域后处理。生产代码沿用 E3。本轮修订交付检查、标准示例测试、版本说明和参数表。未修改数值内核、用户输入键、归档格式或求解器运行路径。

**结论**　安装核对及八组轻量回归通过，本轮范围无未解决的阻断项。代码风格和模块边界检查通过。

## 候选与生产构建

- [候选清单](E4_candidate.sha256)共 449 个文件，涵盖 E3 的 423 条路径、本轮记录与脚本、复现说明及 20 个先前未列入的随附基准案例文件。包含实际编译依赖及随 Runtime 安装的资料。清单不对自身求摘要。由清单单独还原的目录可完成 CPU、CUDA 两套 CMake 配置和本轮测试模块导入。实际编译在完整工作站源码上完成，隔离目录未重复编译。
- [安装清单](E4_runtime.sha256)对应本轮工作站的 44 个文件，含三个生产程序、布局工具和 40 个资料文件。两份 CMake 安装清单的并集与干净前缀一致。共享资料和源码逐文件一致。Ninja 依赖库记录的 110 个 CPU、171 个 CUDA 项目文件均在候选内。二进制摘要仅用于识别本次构建，不能用来判定不同环境重编译是否等效。
- 独立空目录构建 Release。CPU 采用 hf/unified/amcpu，开启 MPI/OpenMP、基准案例。CUDA 采用 hf/deps/amrex，架构 70。AMReX 26.11，两套均开启 FP32 分布存储，关闭测试钩子。系统 Open MPI，Parallel HDF5 1.14.6。更新安装文档后重新安装并验证四个程序的 SHA-256 不变。
- 环境提示仍存在。两套配置中 h5cc 的最小链接探测未解析 H5check_version 和 H5open。CMake 随后成功选用 hf/deps/hdf5/lib/libhdf5.a，两套 HDF5_IS_PARALLEL 均为 TRUE。三个生产程序都包含 H5Pset_fapl_mpio，动态库无缺失，双进程实际读写通过。未改动上游依赖。本次不阻断，迁移构建环境时复查包装器及真实链接。
- [参数表](../../Examples/InputNames.md#可选的固定可渗透积分面)已用随安装提供的形状键说明替换源码树专用链接。明确整组校验可省略 output.file，仍须提供 observer.file。[迁移和恢复步骤](../../Examples/FWH/README.md#归档移交与校验)区分案例包、AA 断点、声学归档和后处理结果。

## 安装验收

[标准示例与旧版回放](check_delivery.py)直接使用安装前缀中的程序、输入、CSV 和独立读者。[回归数据](E4_results.json)记录数值及各测试的通过项。

| 检查 | 本次证据 |
|---|---|
| 标准短序列 | 2 进程 CPU 建案，单卡推进，双卡从 state_26 续算。3,584 行，父段授权 5 帧，子段增加 4 帧。搬迁两段后回读共 9 帧，最大宏观量绝对误差 6.985×10⁻¹⁰，面积向量闭合残差及净质量通量为 0 |
| 长序列 | 使用 acoustic.inputs 采 109 帧，两个面、两个观测点。两进程分别运行时域和频域预检、整组校验及正式积分。核对 complete、源帧数、观测点 ID、有效时间增量、7 个频格及频率。时域总声压最大绝对值 6.026×10⁻¹²，频域总声压最大模 2.024×10⁻¹² |
| 真实旧版本 | 旧版单卡运行原配套示例，确认 V21 子布局 2 和 FwhSegments V2。当前读者识别旧父子链 9 帧，MPI 后处理校验旧版 109 帧并输出时域和频域结果。两项峰值均与当前示例相同。日志标为 legacy_missing_digest，无法补证旧样本内容完整性 |
| 不兼容断点 | 使用旧包继续作业时要求子布局 3。改用重建的新包时，AA 断点元数据已与新包不符，先于 FW-H 组检查拒绝。首次测试预期了后续的组诊断，经核对实际检查顺序后修正断言。两种情形都复测预检和正式运行，均拒绝且未产生子段 |
| 归档恢复 | 移走父段独立的 Complete 及未获授权的尾卷后，子链仍可校验。改动授权卷中一个有限速度值，Python 和 MPI 均报告样本摘要不一致。逐字节恢复可信副本后两者均通过。该验证不允许删除仍需单独使用的完整父段 |

早期 S1 使用旧包身份的 V2 断点迁移实验只适用于当时兼容的包。当前案例包要求形状摘要，不能将该历史结果用于承诺旧断点能直接续接。应保留原环境完成旧作业，已发布的旧声学数据可独立后处理。

## 异常输入及恢复覆盖

- [输入控制](check_controls.py)与[版本矩阵](check_versions.py)覆盖双时钟、空分区、未满卷、参考量、组选择、时频选项冲突、Nyquist 越界、错误整数、未知键、缺失或非法 CSV。V1、V2 测试归档按面元 ID 重排，跨版本混链拒绝。
- [安装版几何与时间轴](check_trust.py)覆盖四种面的描述篡改、空帧及极端时间分辨率。[完整性](check_integrity.py)覆盖清单缺键、非数值字段、缺少 HDF5 属性、断链、错时、损坏样本、换行序、环和 2⁵³ 时间边界。
- [资源与发布](check_post_resources.py)覆盖观测点位置、内存和磁盘不足、悬空链接、抢占发布及目录权限。[时间轴预算](check_axis_budget.py)覆盖长 CSV、65,536 和 150,000 帧结构、短尾块和块边界损坏。长卷结构测试不代表完成同规模积分。
- [续算轻量矩阵](check_restart.py)按 1→2 和 2→1 进程核对非均匀场的逐帧步号、时间及稳定面元顺序下的数据摘要。另检查单帧断点、父目录搬迁、空中间段、授权链及窗口边界。

## 复现

工作站提供 CPU 和 CUDA 两套独立 AMReX 及并行 HDF5。HF 指向依赖的 hf 目录，OLD 指向保留的子布局 2 安装目录。使用两个空构建目录和新的安装前缀。在源码根目录按顺序运行。当前工作站 CUDA 架构参数为 70，其他机器按实配置。

```bash
set -e
export CUDA_VISIBLE_DEVICES=2,3 LBM_GPU_MAP=2,3 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/Tests/FWH:$PWD/Tools:$PYTHONPATH"
sha256sum --quiet -c Tests/FWH/E4_candidate.sha256
flags=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DLBM_DISTRIBUTION_FP32=ON
       -DLBM_ENABLE_TEST_HOOKS=OFF -DHDF5_NO_FIND_PACKAGE_CONFIG_FILE=ON
       "-DHDF5_ROOT=$HF/deps/hdf5" "-DHDF5_DIR=$HF/deps/hdf5/cmake")
cmake -S . -B cpu "${flags[@]}" -DLBM_PREPROCESS_ONLY=ON -DLBM_BUILD_BENCHMARK_CASES=ON -DAMReX_DIR="$HF/unified/amcpu/lib/cmake/AMReX"
cmake -S . -B prod "${flags[@]}" -DLBM_PREPROCESS_ONLY=OFF -DCMAKE_CUDA_ARCHITECTURES=70 -DAMReX_DIR="$HF/deps/amrex/lib/cmake/AMReX"
ninja -C cpu -j4 lbm3d_preprocess lbm3d_post lbm3d_layout
ninja -C prod -j6 lbm3d
cmake --install cpu --component Runtime --prefix "$PWD/runtime"
cmake --install prod --component Runtime --prefix "$PWD/runtime"
python3 Tests/FWH/check_runtime.py Tests/FWH/E4_candidate.sha256 cpu prod runtime local.sha256
(cd runtime && sha256sum --quiet -c ../local.sha256)
b="$PWD/runtime/bin"
args=(--preprocess "$b/lbm3d_preprocess" --solver "$b/lbm3d" --post "$b/lbm3d_post")
python3 Tests/FWH/check_delivery.py runtime delivery.json --legacy-runtime "$OLD"
python3 Tests/FWH/check_trust.py runtime
python3 Tests/FWH/check_integrity.py "${args[@]}"
python3 Tests/FWH/check_controls.py "${args[@]}" --empty-rank
python3 Tests/FWH/check_versions.py --post "$b/lbm3d_post"
python3 Tests/FWH/check_post_resources.py runtime
python3 Tests/FWH/check_axis_budget.py --post "$b/lbm3d_post"
python3 Tests/FWH/check_restart.py "$b/lbm3d_preprocess" "$b/lbm3d" --light --gpus 2,3
```

缺少历史程序时可省略 --legacy-runtime 仅跑当前示例，须把真实旧版回放标为未运行。历史程序与外部依赖不纳入候选。测试输出使用临时目录，退出时释放。

## 边界

本轮仅评估单机交付流程。未开启测试钩子模拟强制掉电，未验证多节点共享存储故障、正式强弱扩展、长时工程声压或目标设备性能。E3 性能记录与 R4 解析声源记录保留各自的构建和适用范围。此次未启动定版审查，未打发布标签。
