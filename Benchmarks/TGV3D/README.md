# 三维全周期 Taylor–Green 涡

TGV 是前处理程序内置的开发案例。`PreprocessCase.cpp` 提供 TGV 初始宏观场、全周期边界和可选的均匀体积力；`exaflow_preprocess` 把它们写入案例包，`exaflow` 只读取包并运行。核心生成平衡分布函数并执行 D3Q19 BGK AA。`case.body_force=0`（默认）为无力，`1` 时读取 `case.force_x/y/z`。均匀场由独立的 `case.kind=uniform` 提供；TGV 边界与 `geometry.is_periodic = 1 1 1` 一致。

以下单例直接传入原生参数，使用[构建目录中的测试程序](TESTS.md#常规门槛)。

```sh
build-preprocess-cpu/lbm3d_preprocess_contract Benchmarks/TGV3D/inputs_physics_64 \
  case.kind=tgv package.path=/tmp/tgv-case
build/lbm3d/lbm3d_solver_contract \
  package.path=/tmp/tgv-case physics.nu=0.06 max_step=64 lbm3d.metrics_interval=16
```

[T00 套件与历史验收结果](TESTS.md)列出构建要求、三类边界的测试命令及各项判据。临时初始场在测试结束后删除，仅保留日志、标量及紧凑摘要。
