# 三维全周期 Taylor–Green 涡

当前求解器只运行三维 D3Q19、FP64、AA 存储的单层全周期 TGV。初始场在单元中心设置密度和三维速度，默认 `tgv.U0=0.02`、`physics.nu=0.06`；`tgv.U0=0` 可用于静止场检查。主程序为 `lbm3d`；`lbm3d_tgv3d_summary` 在内存中统计密度、速度和 19 个分布函数分量，不写全场。

`inputs_physics_64` 是基础输入；`inputs_physics_128`、`inputs_strong_*`、`inputs_weak_*` 和 `inputs_capacity_*` 分别用于精度、扩展与容量。当前求解器固定使用 AA 和四个宏观量，不提供 plotfile/checkpoint 输出；输入文件不包含这些旧开关。`make_inputs.py` 从基础输入生成其他网格。P1 原始物理输入在 [Baseline/TGV3D/](../../Baseline/TGV3D/) 保留，不随当前输入改动。

```sh
cmake --build /path/to/lbm3d-build --target lbm3d_tgv3d_summary
python3 Benchmarks/TGV3D/run_tests.py --mode quick \
  --summary-binary /path/to/lbm3d-build/lbm3d_tgv3d_summary \
  --rank-wrapper Benchmarks/TGV3D/rank_gpu.py \
  --run-root /path/to/new-run-dir
```

完整测试矩阵与多卡命令见 [TESTS.md](TESTS.md)。`run_tests.py --mode full` 增加独立 P1 摘要对照、容量、强弱扩展和稳定性检查；计时程序需从独立的 `LBM_TIMING=ON` 构建提供。强弱扩展脚本固定在第 100 步后同步开始、第 600 步推进完成后停止计时，质量检查与日志输出均在计时窗口外；本轮 [纯推进扩展统计](../../Reports/Performance/lbm3d-aa-advance-only-20261129/report.md)记录了三轮结果。单项脚本 `check_large_precision.py`、`probe_single_gpu_capacity.py`、`run_strong.py`、`run_weak.py` 和 `check_scaling.py` 继续用于对应专项。所有当前测试只保存标量、紧凑字段摘要、计时和日志。

原始 P1 全场验收协议 [protocol.md](protocol.md)、[P1 验收记录](../../Reports/P1/acceptance.md)及 [P2 TGV 验收记录](../../Reports/TGV/p2-tgv-acceptance-20261123.md)作为历史证据保留。仅供 P1 基线构建的 `analyze.cpp` 与 `compare.cpp` 放在 [Baseline/TGV3D/](../../Baseline/TGV3D/)；它们不属于当前 AA 求解器构建。
