# TGV3D 持续测试入口

版本 1.3 的统一入口是 `T00_tgv_suite.py`，冻结配置在 `test_config.json`。该入口只验收三维 CUDA、D3Q19、FP64 分布函数与 AA 的单层全周期 TGV；混合精度使用独立对照脚本。每轮先写 `plan.json` 和环境快照，再执行可用项目，保存 `result.json`、`report.md`、日志及运行目录同级的 `history.json`。状态只用 `passed`、`failed`、`not_run`；未运行项不算通过。

测试脚本按功能编号：`T00_tgv_suite.py` 为统一入口，`T01_large_precision.py` 检查 512³ 在线精度，`T02_capacity_gate.py` 验证固定单卡容量，`T03_single_gpu_limit.py` 搜索给定范围的最大已验证规模，`T04_strong_scaling.py`、`T05_weak_scaling.py` 和 `T06_scaling_efficiency.py` 负责扩展测试。解析模块、输入生成和 GPU 映射工具保留功能名。脚本单元测试以对应编号加 `_unit.py` 命名，可用 `python3 -m unittest discover -s Benchmarks/TGV3D -p 'T*_unit.py'` 运行。

`T07_mixed_precision.py` 是独立的混合精度对照入口：它用相同输入分别运行默认 FP64 和 FP32 偏差存储构建，在 64³/128³ 的物理时刻 0、32、64 记录质量、动能和 23 分量紧凑摘要，并按冻结 P1 判据报告偏差。运行完成与通过 P1 严格判据分别记录。

摘要程序来自普通构建的 `lbm3d_tgv3d_summary`；计时程序来自单独 `LBM_TIMING=ON` 构建的 `lbm3d`。精度检查使用 [P1 双精度冻结数据](reference_p1_fp64.json)，无需旧求解器二进制。

```sh
python3 Benchmarks/TGV3D/T00_tgv_suite.py \
  --mode quick \
  --summary-binary /path/to/summary-build/lbm3d_tgv3d_summary \
  --mpirun mpirun \
  --mpi-options '--mca pml ucx --mca pml_ucx_tls any --mca btl ^uct' \
  --rank-wrapper Benchmarks/TGV3D/rank_gpu.py \
  --run-root /path/to/test-runs/quick-001
```

```sh
python3 Benchmarks/TGV3D/T00_tgv_suite.py \
  --mode full \
  --summary-binary /path/to/summary-build/lbm3d_tgv3d_summary \
  --timing-binary /path/to/timing-build/lbm3d \
  --mpirun mpirun \
  --mpi-options '--mca pml ucx --mca pml_ucx_tls any --mca btl ^uct' \
  --rank-wrapper Benchmarks/TGV3D/rank_gpu.py \
  --run-root /path/to/test-runs/full-001
```

需要入口内重建时传 `--summary-build-dir`、`--timing-build-dir`，必要时用 `--cmake` 指定 CMake 3.25 以上程序。每轮使用新运行目录；`--plan-only` 不调用 GPU。`--only CHECK` 可单独复跑，但其余项目仍为 `not_run`。GPU 映射固定为 1 卡 `0`、2 卡 `0,2`、4 卡 `0,1,2,3`；复跑沿用环境快照中的 MPI/UCX 动态库路径。

| 项目 | 快速 | 完整 | 判据 |
| --- | --- | --- | --- |
| 摘要构建 | 是 | 是 | 目标文件、可执行权限和 SHA-256；显式重建时 CMake 成功 |
| 计时构建 | — | 是 | 独立计时二进制及同步 500 步计时标记 |
| 64³/128³ 在线精度 | 是 | 是 | 物理时间 0/32/64，九项物理判据、P1 标量及 23 分量紧凑场摘要对照 |
| 1/2/4 卡紧凑场一致 | 是 | 是 | 128³ 运行 10 与 11 步；位置指纹一致，数值统计差不大于 `1e-9`，halo 有效 |
| 536³ 单卡容量 | — | 是 | 10 步预检及至少 100 步，记录峰值显存与在线数值诊断 |
| 1/2/4 卡强弱扩展 | — | 是 | 512³ 强扩展、每卡 512³ 弱扩展；100 步预热、500 步纯推进计时，各配置三轮 |
| 扩展效率 | — | 是 | 双卡和四卡强、弱效率均严格大于 85% |
| 稳定性 | — | 是 | 单卡 256³ 至少 600 秒，在线检查质量、动能、正性和非有限值 |

完整硬件验收适用于 4 张 V100 32 GB。缺少所需 GPU、二进制或 MPI 时对应项目为 `not_run`。当前测试不写 plotfile、checkpoint、HDF5 或 ADIOS 全场文件。紧凑位置指纹不能代替逐格逐位比较。

## 单卡最大已验证规模

固定 536³ 验收由完整模式运行。需要探索当前机器上的单卡容量上限时，使用独立的 `T03_single_gpu_limit.py`：

```sh
python3 Benchmarks/TGV3D/T03_single_gpu_limit.py \
  /path/to/lbm3d_tgv3d_summary Benchmarks/TGV3D /path/to/new-capacity-run \
  --min-n 536 --max-n 560 --step-n 8 --steps 100 --gpu-index 0
```

脚本按网格边长递增测试，每档先运行 10 步，再以新进程运行至少 100 步，复用 `T02_capacity_gate.py` 的 FP64、AA、无常驻宏观场、质量、正性、在线诊断、峰值显存和无全场输出判据。默认要求测试前 GPU 已用显存不超过 1024 MiB；`--plan-only` 只列出将测试的网格。`capacity_search.json` 记录最大通过网格和第一个未通过网格；若整个范围通过，需增大 `--max-n` 才能找到失败边界。该结果只说明给定二进制、GPU、空闲显存、网格配置和步数下的最大已验证规模，不等同于硬件的绝对上限。

最大容量搜索使用 `--arena-init-size 0` 关闭 AMReX Arena 的初始预申请；`--max-grid-size` 可比较不同网格块大小，混合精度构建另传 `--f-bytes 4`。2026-11-30 在各自独占的 V100-SXM2-32GB 上，固定一 MPI 进程、一层 ghost、`blocking_factor=8`、每档 10 步预检和独立 100 步运行，按边长 8 格递增得到：

| 存储 | `max_grid_size` | 最大通过规模 | 格点数 | 通过规模峰值 | 下一档及结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| FP64 | 64 | 576³ | 191,102,976 | 30,979 MiB | 584³，GPU OOM |
| FP64 | 128 | 592³ | 207,474,688 | 32,117 MiB | 600³，GPU OOM |
| FP32 静止平衡态偏差，FP64 运算 | 64 | 720³ | 373,248,000 | 31,263 MiB | 728³，GPU OOM |
| FP32 静止平衡态偏差，FP64 运算 | 128 | 744³ | 411,830,784 | 31,897 MiB | 752³，GPU OOM |

四个通过规模的质量、正性、有限性和在线诊断均通过，没有全场输出；下一档均在初始化分配时由 AMReX 报告显存不足。紧凑原始指标见 [容量测试数据](capacity_limits_20261130.json)。这是上述配置、步长和两张同型号 GPU 的最大已验证规模；`max_grid_size=128` 的单步性能尚未对照，混合精度仍未通过 P1 严格精度门槛。

## 混合精度对照

使用独立构建目录，以 `-DLBM_DISTRIBUTION_FP32=ON` 编译 FP32 偏差存储版本；默认构建保留 FP64 分布函数。对照命令：

```sh
python3 Benchmarks/TGV3D/T07_mixed_precision.py \
  /path/to/fp64/lbm3d_tgv3d_summary \
  /path/to/mixed/lbm3d_tgv3d_summary \
  Benchmarks/TGV3D /path/to/new-mixed-run
```

容量脚本可用 `--f-bytes 4` 检查混合精度构建，计算精度仍用默认 `--real-bytes 8`。在线诊断输出物理分布函数与 FP64 宏观量，不写全场文件。

2026-11-30 在 V100-SXM2-32GB 上的实验结果：默认 FP64 构建通过 P1 严格对照；FP32 偏差存储构建完成 64³/128³ 相同时刻测试，但初始场最大误差为 `6.14e-10`，超过 FP64 的 `1e-12` 门槛，23 分量摘要的最坏 P1 比值为 `3.43`，因此不视为通过 P1。六个标量参考检查、质量守恒、能量衰减和有限性检查通过；512³ 到物理时刻 64 的平均动能与 FP64 对照相差约 `7.72e-10`（相对值），原 FP64 初始场门槛仍未通过。1/2/4 卡的偶步和奇步紧凑场一致性检查通过。单卡 608³（224,755,712 格点）通过 10 步预检与 100 步运行，设备显存峰值 `24,699 MiB`，没有全场输出。该路线保持实验性，不替代默认 FP64 构建。

单卡 608³、`max_grid_size=64` 时，19 分量 FP32 有效区约 `16,290 MiB`，一层完整 MultiFab ghost 约 `1,661 MiB`，合计 `17,951 MiB`。该运行没有跨 MPI 进程的收发缓冲；AMReX Arena 报告最高使用 `17,989 MB`、最高分配 `24,375 MB`。本机 AMReX 26.11 默认预申请约 75% 的 GPU 显存。另做 10 步容量探测：`amrex.the_arena_init_size=0` 时峰值为 `19,539 MiB`；再设 `amr.max_grid_size=128` 时为 `17,631 MiB`，对应理论分布函数含 ghost 约 `17,107 MiB`。上述 100 步容量边界进一步验证了这两项参数对可运行规模的影响；`max_grid_size=128` 的性能仍需单独计时。`T02_capacity_gate.py` 的 `--arena-init-size` 和 `--max-grid-size` 可复现配置。
