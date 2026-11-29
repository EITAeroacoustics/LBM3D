# TGV3D 持续测试入口

版本 1.2 的统一入口是 `run_tests.py`，冻结配置在 `test_config.json`。当前只测试三维 CUDA、D3Q19、FP64 AA 的单层全周期 TGV。每轮先写 `plan.json` 和环境快照，再执行可用项目，保存 `result.json`、`report.md`、日志及运行目录同级的 `history.json`。状态只用 `passed`、`failed`、`not_run`；未运行项不算通过。

摘要程序来自普通构建的 `lbm3d_tgv3d_summary`；计时程序来自单独 `LBM_TIMING=ON` 构建的 `lbm3d`。精度检查使用 [P1 双精度冻结数据](reference_p1_fp64.json)，无需旧求解器二进制。

```sh
python3 Benchmarks/TGV3D/run_tests.py \
  --mode quick \
  --summary-binary /path/to/summary-build/lbm3d_tgv3d_summary \
  --mpirun mpirun \
  --mpi-options '--mca pml ucx --mca pml_ucx_tls any --mca btl ^uct' \
  --rank-wrapper Benchmarks/TGV3D/rank_gpu.py \
  --run-root /path/to/test-runs/quick-001
```

```sh
python3 Benchmarks/TGV3D/run_tests.py \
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
