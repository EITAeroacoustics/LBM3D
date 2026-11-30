# TGV3D 持续测试入口

版本 1.3 的统一入口是 `T00_tgv_suite.py`，冻结配置在 `test_config.json`。当前只测试三维 CUDA、D3Q19、FP64 AA 的单层全周期 TGV。每轮先写 `plan.json` 和环境快照，再执行可用项目，保存 `result.json`、`report.md`、日志及运行目录同级的 `history.json`。状态只用 `passed`、`failed`、`not_run`；未运行项不算通过。

测试脚本按功能编号：`T00_tgv_suite.py` 为统一入口，`T01_large_precision.py` 检查 512³ 在线精度，`T02_capacity_gate.py` 验证固定单卡容量，`T03_single_gpu_limit.py` 搜索给定范围的最大已验证规模，`T04_strong_scaling.py`、`T05_weak_scaling.py` 和 `T06_scaling_efficiency.py` 负责扩展测试。解析模块、输入生成和 GPU 映射工具保留功能名。脚本单元测试以对应编号加 `_unit.py` 命名，可用 `python3 -m unittest discover -s Benchmarks/TGV3D -p 'T*_unit.py'` 运行。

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
