# 探针分组变更稳定化审查（2026-12-11）

## 对象与基线

- 目标：固定探针按组设置输入、输出、`rho/ux/uy/uz` 字段和粗时间步整数采样间隔；同组写同一 CSV，不同组独立设置。兼容原有单组输入。
- 审查时 `HEAD=7267208`。工作树同时含有此前其他任务的大量未提交改动；本次归属按需求及调用链确定，无法把 `HEAD` 到当前工作树的全部差异视为探针变更。审查文件为 `Source/Application/{RunDiagnostics.H,RunDiagnostics.cpp,SamplePoints.H,SamplePoints.cpp,RunRefinedPackage.cpp}`、`Tests/Core/T22_probe_series.py` 及直接相关说明。没有公共安装头文件或导出目标属于本次变更。
- 这是单项功能审查，不是候选版本定版或球体物理验收。

## 发现与处置

- 单层在完整推进后采样；分层在 `FixedHierarchyDriver` 完成两个细步及限制后，按 L0 粗步采样。细层探针记录对应 `level_step`。采样调用 `PhysicalPopulationReader::ReadMoments`，只读物理宏观量；未改变 D3Q19/BGK/AA、FP32 偏差存储、Halo 或案例包。
- 每组根 rank 读取坐标，按实际块映射将点只分发给所属 rank；初始化时汇集一次点序号，采样时只汇集所选 FP64 宏观分量。各 rank 按同一组顺序进入 collective，零本地点的 rank 仍参与。MPI 调用由 `BL_MPI_REQUIRE` 检查，GPU 读取和主机暂存前后有 stream 同步。
- 每组最多 65,536 个点；每次缓冲至多 64 个采样事件，并以 8 MiB 为目标限制值缓冲。最坏 4 字段 × 65,536 点 × 4 事件 = 8 MiB 值数据／组／rank（设备和主机各一份）；单次 `MPI_Gatherv` 不超过 1,048,576 个 FP64 值／组、8 MiB，低于 `int` 计数上限。根 rank 在 flush 时另有两份同规模临时值数组。内存随启用的组数线性增长；大量组同时启用时应测实际峰值，这不阻断当前有界功能。
- 每组只有根 rank 写 CSV，先写 `.partial`，完成并关闭后才改名发布。输入、输出、其他组输出与 `.partial` 路径冲突有检查；2 rank 故障注入产生明确错误并退出，未挂起。
- 未发现需要修复的本项阻断缺陷。本轮未改数值源码，仅新增此审查记录。

## 验证证据

- 本地：`python3 Tools/check_module_boundaries.py`、`python3 -m py_compile Tests/Core/T22_probe_series.py`、`python3 -m ruff check Tests/Core/T22_probe_series.py`、`python3 -m ruff format --check Tests/Core/T22_probe_series.py`、`clang-format --dry-run --Werror`（上述五个 C++ 文件）及 `git diff --check` 均通过。
- GPU 工作站：`hanbo@10.32.2.11`，4 × Tesla V100-SXM2-32GB；源码 `/home/hanbo/workspace/LBM/deps/lbm3d-architecture-source-20261211`。本地与远端 `RunDiagnostics.cpp` SHA-256 均为 `d4fc754acbd18c83bc0b222293752008cd2ec82abad518a0856b1d40e8260007`，`SamplePoints.cpp` 均为 `4ca4d1c9384597308e423bb1774e30e4c360ceb22af5b7f7421bb35cd8324b3b`，`T22_probe_series.py` 均为 `f116eac5b88791faf6e070314b026f04ebb50b72271b31b3b8359b49188bffdb`。
- 验证构建：`/home/hanbo/workspace/LBM/deps/lbm3d-architecture-build-20261211/lbm3d`，SHA-256 `8fa60778dcc73878a379058f8edc314c4fb265c312684a9f70cc3588958957c4`；`LBM_DISTRIBUTION_FP32=ON`、`LBM_ENABLE_TEST_HOOKS=ON`，AMReX 路径 `/home/hanbo/workspace/LBM/deps/amrex-26.11-install-3d-mpi-cuda/lib/cmake/AMReX`。CPU 前处理为 `/home/hanbo/workspace/LBM/deps/lbm3d-architecture-pre-build-20261211/lbm3d_preprocess`。
- 命令：`python3 Tests/Core/T22_probe_series.py <上述前处理程序> <上述验证求解器> /home/hanbo/workspace/LBM/deps/lbm3d-probe-groups-stabilization-20261211`。**通过**，输出 `PROBE_SERIES_PASS ranks=1,2,4 single_steps=4 refined_steps=2`；日志与 CSV 留在该目录，命令输出日志为同名 `.log`。测试覆盖单层及两层、奇偶步、不同字段与间隔、细层探针、跨 rank 字节一致、末步采样与直接采样一致、超过 64 次缓冲刷新、非法配置拒绝。
- 生产构建：`/home/hanbo/workspace/LBM/deps/lbm3d-architecture-prod-build-20261211/lbm3d`，SHA-256 `0a55710e4b3f5a7ecbd01bc8c80ad6b24b59ca56f5ff5699c271c3e7a551e01c`；`LBM_DISTRIBUTION_FP32=ON`、`LBM_ENABLE_TEST_HOOKS=OFF`。单卡两粗步细层 `uy` 采样通过，`prod_fine.csv` 前三行与验证构建 `group_fine_r1.csv` 相同；日志在上述运行目录的 `prod_fine.log`。
- 2 rank 错误输入：将分组输出设为其输入，运行 `mpirun -np 2` 并加 25 秒超时；退出码非零且非超时码 124，日志 `/home/hanbo/workspace/LBM/deps/lbm3d-probe-groups-negative-r2-20261211.log` 包含 `Probe output overlaps an input or sample output`。
- **未运行**：`Tests/PackageConsumer`（本项没有安装接口变更）；SquareDuctScaling 128／256／512（未改推进性能路径，探针属于可选诊断）；球体物理、AA/halo 专项门槛（这些路径未改）。未作大批量探针组的峰值内存与共享文件系统吞吐基准，因此不宣称此功能在任意组数下的性能。

## 结论

本次探针分组变更**已收敛**。现有证据支持其配置、粗步采样、MPI 所有权与输出一致性；不据此扩展任何物理精度或大规模 I/O 性能结论。
