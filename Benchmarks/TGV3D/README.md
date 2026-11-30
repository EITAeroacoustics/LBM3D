# 三维全周期 Taylor–Green 涡

当前求解器只运行三维 D3Q19、FP64、AA 存储的单层全周期 TGV。初始场默认 `tgv.U0=0.02`、`physics.nu=0.06`；`tgv.U0=0` 可用于静止场检查。主程序为 `lbm3d`；`lbm3d_tgv3d_summary` 在线统计密度、速度和 19 个分布函数分量，不写全场。

`inputs_physics_64` 是基础输入；`inputs_physics_128`、`inputs_strong_*` 和 `inputs_weak_*` 分别用于精度与扩展。容量脚本调用 `make_inputs.py` 动态生成目标网格输入。已验证的 P1 双精度标量与 23 分量紧凑场摘要保存在 [reference_p1_fp64.json](reference_p1_fp64.json)，供当前精度回归直接对照。

```sh
cmake --build /path/to/lbm3d-build --target lbm3d_tgv3d_summary
python3 Benchmarks/TGV3D/T00_tgv_suite.py --mode quick \
  --summary-binary /path/to/lbm3d-build/lbm3d_tgv3d_summary \
  --rank-wrapper Benchmarks/TGV3D/rank_gpu.py \
  --run-root /path/to/new-run-dir
```

完整测试矩阵与多卡命令见 [TESTS.md](TESTS.md)。快速精度检查同时对照冻结的 P1 数值；完整模式增加固定 536³ 容量、强弱扩展和稳定性检查。计时程序需从独立的 `LBM_TIMING=ON` 构建提供。独立的 `T03_single_gpu_limit.py` 在指定范围搜索单卡最大已验证规模；`T01_large_precision.py`、`T02_capacity_gate.py`、`T04_strong_scaling.py`、`T05_weak_scaling.py` 和 `T06_scaling_efficiency.py` 用于对应专项。测试只保存标量、紧凑场摘要、计时和日志。
