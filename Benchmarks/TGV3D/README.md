# 三维全周期 Taylor–Green 涡

这是当前 LBM3D 的运行案例。网格为三维全周期；基础输入的初始振幅为 `tgv.U0=0.02`、黏性为 `physics.nu=0.06`。设 `tgv.U0=0` 可检查静止场。计算与诊断均使用 FP64；默认构建以 FP32 存储静止平衡态偏差。

`CaseDefinition.cpp` 在案例入口选择初始宏观场和体积力，并使用 `CaseDefinition` 默认的全周期边界；平衡态生成、AA 推进、Halo 交换和运行控制由问题无关的求解器负责。`case.initial_field=1`（默认）选择 TGV，`0` 选择均匀场，均匀场可用 `case.rho/ux/uy/uz` 设置，默认静止且 `ρ=1`。`case.body_force=0`（默认）表示无力，`1` 表示均匀力，此时须提供 `case.force_x/y/z` 三个分量。其他选择值会明确报错。方管解析验证程序保持其固定的静止初始场和 `duct.force_y`，不通过这些选项改变验收问题。`FieldSummary.cpp` 生成紧凑字段摘要，`TgvDiagnostics.cpp` 的物理指标只用于默认 TGV 无力案例。边界与输入中的 `geometry.is_periodic = 1 1 1` 一致。

`inputs_physics_64` 是基础输入；`inputs_smoke_64` 用于短程 AA 奇偶步和多卡门槛；`inputs_dns_re1600_128/256/512` 用于公开 DNS 精度验收。当前效率测试的 `grid_size` 可选 128、256、512，默认 128：强扩展总计 `grid_size³`，弱扩展每卡 `grid_size³`，2／4 卡沿 z 方向分别扩展 2／4 倍；默认 64 分块，10 步预热加 50 步纯推进计时。对应输入为 `inputs_strong_*` 与 `inputs_weak_*gpu`；旧 736³ 输入和四卡 `1×2×2` 输入只保留作历史对照。容量脚本通过 `make_inputs.py` 生成目标网格输入。主程序 `lbm3d` 推进求解；摘要程序 `lbm3d_tgv3d_summary` 归约密度、速度和分布函数统计，不写全场。

```sh
cmake --build /path/to/lbm3d-build --target lbm3d_tgv3d_summary
/path/to/lbm3d-build/lbm3d Benchmarks/TGV3D/inputs_physics_64
python3 Benchmarks/TGV3D/T07_dns_re1600.py \
  --binary /path/to/lbm3d-build/lbm3d_tgv3d_summary \
  --run-root /path/to/new-run-dir
```

DNS 判据和单卡容量搜索见 [TESTS.md](TESTS.md)。P1 双精度标量与紧凑场基准保存在 [reference_p1_fp64.json](reference_p1_fp64.json)，仅用于历史复现。测试只保存标量、紧凑摘要、计时和日志；计时程序须从独立的 `LBM_TIMING=ON` 构建提供。
