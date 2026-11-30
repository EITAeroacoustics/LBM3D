# 三维全周期 Taylor–Green 涡

这是当前 LBM3D 的运行案例。网格为三维全周期；初始振幅默认 `tgv.U0=0.02`，示例输入指定 `physics.nu=0.06`（求解器要求显式提供黏性）。设 `tgv.U0=0` 可检查静止场。计算与诊断均使用 FP64，分布函数存储精度由构建选项选择。默认构建为 FP64 存储，FP32 静止平衡态偏差存储仅用于独立实验对照。

`inputs_physics_64` 是基础输入；`inputs_physics_128` 用于精度检查，`inputs_strong_*` 和 `inputs_weak_*` 用于多卡扩展。容量脚本通过 `make_inputs.py` 生成目标网格输入。主程序 `lbm3d` 推进求解；摘要程序 `lbm3d_tgv3d_summary` 归约密度、速度和分布函数统计，不写全场。

```sh
cmake --build /path/to/lbm3d-build --target lbm3d_tgv3d_summary
/path/to/lbm3d-build/lbm3d Benchmarks/TGV3D/inputs_physics_64
python3 Benchmarks/TGV3D/T00_tgv_suite.py --mode quick \
  --summary-binary /path/to/lbm3d-build/lbm3d_tgv3d_summary \
  --rank-wrapper Benchmarks/TGV3D/rank_gpu.py \
  --run-root /path/to/new-run-dir
```

完整测试矩阵、混合精度对照及单卡容量搜索见 [TESTS.md](TESTS.md)。P1 双精度标量与紧凑场基准保存在 [reference_p1_fp64.json](reference_p1_fp64.json)。测试只保存标量、紧凑摘要、计时和日志；计时程序须从独立的 `LBM_TIMING=ON` 构建提供。
