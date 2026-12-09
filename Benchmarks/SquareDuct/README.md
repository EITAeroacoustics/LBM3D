# Strack–Cook 方管体积力案例

方管沿 y 周期，x、z 四壁为半格无滑移回弹，并施加恒定 y 向体积力。前处理案例定义把 `duct.force_y` 写入 `PreprocessCase::uniform_body_force.y`，初始速度为零；通用求解器使用 Guo 力项及半步动量修正。

下述 2026-12-02 解析剖面验收来自二阶平衡态构建；当前三阶平衡态须重新运行该物理判据。

```sh
build-preprocess-cpu/lbm3d_preprocess Benchmarks/SquareDuct/inputs_duct_32 \
  case.kind=square_duct package.path=/tmp/duct-case
build/lbm3d/lbm3d \
  package.path=/tmp/duct-case physics.nu=0.06 max_step=400
```

解析剖面测试脚本只调用这两个程序。求解器按需输出一个宏观场截面；脚本在 Python 中计算瞬态和稳态速度剖面的相对 L2 误差、横向速度均方根与平均密度，然后删除截面文件。

```sh
python3 Benchmarks/SquareDuct/T14_square_duct.py \
  build/lbm3d/lbm3d /path/to/new-duct-run \
  --preprocess build-preprocess-cpu/lbm3d_preprocess
```

`T14` 在 GPU 工作站运行 16／32／64 横向网格，并在 32 档比较 1／2／4 卡。它固定格点松弛时间 `τ=0.68`，随格距把 `physics.nu` 按 `dx`、`duct.force_y` 按 `dx²` 缩放。两种剖面误差需小于 2%，相邻两档收敛阶至少 1.5，多卡指标须一致且实际发生 MPI Halo 交换。2026-12-02 的验收数据见 [validation_20261202.json](validation_20261202.json)；它验证当前恒定均匀体积力与壁面组合，不覆盖时空变化的体积力。

方管的强、弱并行扩展单列于 [SquareDuctScaling](../SquareDuctScaling/README.md)；本案例只承担解析剖面精度验收。
