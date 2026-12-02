# 三维全周期 Taylor–Green 涡

TGV 是前处理程序内置的开发案例。`CaseDefinition.cpp` 提供初始宏观场、全周期边界和可选的均匀体积力；`lbm3d_preprocess` 把它们写入案例包，`lbm3d` 只读取包并运行。核心生成平衡分布函数并执行 D3Q19 BGK AA。`case.initial_field=1`（默认）为 TGV，`0` 为由 `case.rho/ux/uy/uz` 指定的均匀场；`case.body_force=0`（默认）为无力，`1` 时读取 `case.force_x/y/z`。边界与 `geometry.is_periodic = 1 1 1` 一致。

```sh
build/lbm3d/lbm3d_preprocess Benchmarks/TGV3D/inputs_physics_64 \
  case.kind=tgv package.path=/tmp/tgv-case
build/lbm3d/lbm3d /tmp/tgv-case/inputs \
  package.path=/tmp/tgv-case max_step=64 lbm3d.metrics_interval=16
```

当前功能回归与并行案例包检查只需已构建的两个程序：

```sh
python3 Benchmarks/TGV3D/T00_case_suite.py \
  build/lbm3d/lbm3d_preprocess build/lbm3d/lbm3d /path/to/new-run-dir
```

`--checks smoke,package,duct,strong,weak` 可显式选择测试；强弱扩展的 `--grid` 可选 128／256／512，默认 128。扩展脚本先生成临时案例包，再以 10 步预热、50 步纯推进计时。测试目录只保留日志、标量及紧凑摘要；临时初始场在结束后删除。输入与历史验收结果见 [TESTS.md](TESTS.md)。
