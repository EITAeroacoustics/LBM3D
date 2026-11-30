# TGV3D 测试

`T00_tgv_suite.py`（版本 1.3）是 FP64 AA 的统一入口，冻结矩阵在 [test_config.json](test_config.json)。运行前须在独立构建目录显式配置 `-DLBM_DISTRIBUTION_FP32=OFF`；入口会检查可用的 CMake 缓存并拒绝混合精度构建。它先保存计划和环境快照，再逐项执行并写入 `result.json`、`report.md` 和日志；`not_run` 不算通过。混合精度另用 `T07_mixed_precision.py` 对照，不进入 FP64 验收。

## 统一入口与判据

```sh
python3 Benchmarks/TGV3D/T00_tgv_suite.py --mode quick \
  --summary-binary /path/to/lbm3d_tgv3d_summary \
  --mpirun mpirun \
  --mpi-options '--mca pml ucx --mca pml_ucx_tls any --mca btl ^uct' \
  --rank-wrapper Benchmarks/TGV3D/rank_gpu.py \
  --run-root /path/to/new-run-dir
```

完整模式改为 `--mode full`，并增加独立 `LBM_TIMING=ON` 构建的 `--timing-binary /path/to/lbm3d`。需要重建时传 `--summary-build-dir`、`--timing-build-dir`；`--only CHECK` 可复跑单项，`--plan-only` 不占用 GPU。每轮使用新的运行目录。

| 检查 | 快速 | 完整 | 主要判据 |
| --- | --- | --- | --- |
| 构建、64³/128³ 精度、1/2/4 卡紧凑场 | 是 | 是 | 冻结 P1 标量和 23 分量摘要；偶步 10、奇步 11 的位置指纹一致、数值差 ≤ `1e-9` |
| 固定 536³ 容量、256³ 稳定性 | — | 是 | 容量 10 步预检与 ≥100 步；稳定性 ≥600 秒；质量、正性、有限性与无全场输出 |
| 512³ 强扩展、每卡 512³ 弱扩展 | — | 是 | 1/2/4 卡各三轮；预热 100 步后只计 500 步推进；双/四卡强、弱效率均严格 >85% |

完整矩阵适用于 4×V100 32 GB。计时不含初始化和 I/O；缺少 GPU、MPI 或二进制时标为 `not_run`。测试不写 plotfile、checkpoint、HDF5 或 ADIOS 全场文件。精度参考为 [P1 冻结数据](reference_p1_fp64.json)；紧凑位置指纹不等于逐格逐位证明。代码提交前的审查门槛见 [AGENTS.md](../../AGENTS.md)。

专项脚本：`T01_large_precision.py` 检查 512³ 在线精度；`T02_capacity_gate.py` 验证固定容量；`T03_single_gpu_limit.py` 搜索单卡容量边界；`T04_strong_scaling.py`、`T05_weak_scaling.py`、`T06_scaling_efficiency.py` 检查扩展；`T07_mixed_precision.py` 负责独立混合精度对照。单元测试运行 `python3 -m unittest discover -s Benchmarks/TGV3D -p 'T*_unit.py'`。

## 单卡容量边界

```sh
python3 Benchmarks/TGV3D/T03_single_gpu_limit.py \
  /path/to/lbm3d_tgv3d_summary Benchmarks/TGV3D /path/to/new-capacity-run \
  --min-n 576 --max-n 600 --step-n 8 --steps 100 --gpu-index 0 \
  --arena-init-size 0 --max-grid-size 64
```

最大容量搜索将 AMReX Arena 的**初始**预申请设为 0，运行时仍按需分配；本机 AMReX 26.11 默认初始预申请约 75% GPU 显存。`T02` 和 `T03` 默认按混合精度的 `--f-bytes 4` 检查；FP64 构建须显式传 `--f-bytes 8`。`max_grid_size=128` 是单独标记的容量配置，默认仍为 64。每档先跑 10 步，再以新进程跑 100 步；结果只界定给定配置和边长步长下的最大已验证规模。

2026-11-30 的 1 进程、单卡 V100-SXM2-32GB 测试（`blocking_factor=8`，边长每档增加 8）：

| 存储 | `max_grid_size` | 最大通过规模 | 格点数 | 峰值显存 | 下一档 |
| --- | ---: | ---: | ---: | ---: | --- |
| FP64 | 64 | 576³ | 191,102,976 | 30,979 MiB | 584³，OOM |
| FP64 | 128 | 592³ | 207,474,688 | 32,117 MiB | 600³，OOM |
| FP32 偏差／FP64 运算 | 64 | 720³ | 373,248,000 | 31,263 MiB | 728³，OOM |
| FP32 偏差／FP64 运算 | 128 | 744³ | 411,830,784 | 31,897 MiB | 752³，OOM |

四个通过规模都完成独立的 10 步和 100 步运行，并通过质量、正性、有限性和在线诊断；下一档均在初始化分配时 OOM。二进制哈希、GPU、标量结果与日志校验值保存在 [capacity_limits_20261130.json](capacity_limits_20261130.json)。`max_grid_size=128` 的单步性能尚未对照。

## 混合精度对照

```sh
python3 Benchmarks/TGV3D/T07_mixed_precision.py \
  /path/to/fp64/lbm3d_tgv3d_summary \
  /path/to/mixed/lbm3d_tgv3d_summary \
  Benchmarks/TGV3D /path/to/new-mixed-run
```

`T07` 在 64³/128³ 的物理时刻 0、32、64 对照 FP64 与 FP32 静止平衡态偏差存储。2026-11-30 的 FP64 构建通过 P1；混合构建初始场最大误差 `6.14e-10`，超过 `1e-12` 门槛，23 分量摘要最坏 P1 比值 `3.43`，**未通过 P1**。混合构建的标量参考、质量、能量衰减和有限性检查通过；容量通过不改变精度结论。
