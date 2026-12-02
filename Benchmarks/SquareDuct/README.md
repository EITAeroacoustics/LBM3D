# Strack–Cook 方管体积力案例

该案例按 [Strack 与 Cook 的方管算例](https://electronicsandbooks.com/edt/manual/Magazine/I/International%20Journal%20for%20Numerical%20Methods%20in%20Fluids/2007%20Volume%2055/2/114130860.pdf#page=8)设置：流向 y 周期，x、z 四壁半格无滑移回弹，恒定 y 向体积力。案例把 `duct.force_y` 作为单位体积力密度写入 `CaseDefinition::uniform_body_force.y`，初始物理速度为零。求解器采用 [Guo 等人的力项](https://pubmed.ncbi.nlm.nih.gov/12006014/)及半步动量修正；此处验证的是相同方管物理问题和解析解，并非逐位复现论文的离散力项。

## 运行

```sh
cmake --build build/lbm3d --target lbm3d_square_duct
build/lbm3d/lbm3d_square_duct Benchmarks/SquareDuct/inputs_duct_32
```

程序只输出标量 `DUCT_METRICS`，不写全场。`relative_l2` 对照当前物理时间的启动流解析剖面，`steady_relative_l2` 对照论文使用的稳态解析剖面。两者均在全部有效格点上计算轴向速度的相对 L2 范数；`transverse_rms` 检查横向速度，`mean_rho` 检查密度。示例输入运行 400 步，主要用于快速检查启动流；稳态与网格收敛由以下测试完成。

```sh
python3 Benchmarks/SquareDuct/T14_square_duct.py \
  build/lbm3d/lbm3d_square_duct /path/to/new-duct-run
```

`T14` 在 GPU 工作站运行 16／32／64 横向网格，并在 32 档比较 1／2／4 卡。它固定格点松弛时间 `τ=0.68`：随横向格距 `dx` 缩小，将 `physics.nu` 按 `dx`、`duct.force_y` 按 `dx²` 缩放，将物理时间按 `1/dx` 放大。这样维持相同的无量纲方管流动和接近稳态的衰减程度，并降低格点马赫数。该缩放遵循论文的固定松弛参数细化口径。测试要求两种剖面误差均小于 2%，相邻两档收敛阶均至少 1.5，并核对多卡标量一致性及 MPI halo 实际收发。结果只记录日志与 `result.json`。

2026-12-02 的 GPU 工作站验收，稳态相对 L2 误差在 16／32／64 档分别为 `0.005640`、`0.001447`、`0.000412`；瞬态参考误差分别为 `0.005592`、`0.001397`、`0.000356`。稳态收敛阶约为 `1.96`、`1.81`，瞬态约为 `2.00`、`1.97`；32 档的 1／2／4 卡标量一致。[验收数据](validation_20261202.json)保存二进制及输入哈希、GPU 映射、Arena 峰值和远端日志位置。此结果验证当前恒定均匀体积力与壁面组合，不覆盖空间变化或随时间变化的体积力。
