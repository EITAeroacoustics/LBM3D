# Strack–Cook 方管体积力案例

方管沿 y 周期，x、z 四壁为半格无滑移回弹，并施加恒定 y 向体积力。前处理案例定义把 `duct.force_y` 写入 `PreprocessCase::uniform_body_force.y`，初始速度为零；通用求解器使用 Guo 力项及半步动量修正。

T14 解析验证和 T16 强弱扩展共用以下边界设置。两端周期连接，四壁位于最外层格心外半格，流道宽度为 `N dx`。无入口、出口、指定压差或缓冲。密度初值为 1，初始静止，驱动只来自均匀的正 y 向体积力。对照解析解时取 x-z 截面的 y 向速度。

```ini
boundary.x_min.type = no_slip_wall
boundary.x_max.type = no_slip_wall
boundary.y_min.type = periodic
boundary.y_max.type = periodic
boundary.z_min.type = no_slip_wall
boundary.z_max.type = no_slip_wall
```

[32 格演示输入](../../Examples/SquareDuct/preprocess.inputs)及下方 400 步命令用于检查运行和截面输出。严格复现 T14 时用脚本生成每档输入。32 档为 32 × 8 × 32，格宽 0.5，运动黏度 0.03，体积力密度 0.000015，推进 8000 步。T16 使用相同边界，按测试规模调整流向长度和分块，计时不含场输出。

2026-12-13 三阶平衡态生产构建通过 [T14 解析剖面检查](validation_20261213.json)。相邻两档的瞬态收敛阶为 1.997 和 2.000，稳态收敛阶为 1.959 和 1.837。32 档的 1、2、4 卡指标满足一致性门槛。

| 横截面 | 计算步数 | 瞬态相对 L2 | 稳态相对 L2 |
| --- | ---: | ---: | ---: |
| 16 × 16 | 2000 | 0.5596% | 0.5644% |
| 32 × 32 | 8000 | 0.1402% | 0.1452% |
| 64 × 64 | 32000 | 0.0351% | 0.0406% |

```sh
build-preprocess-cpu/lbm3d_preprocess_contract Benchmarks/SquareDuct/inputs_duct_32 \
  case.kind=square_duct package.path=/tmp/duct-case
build/lbm3d/lbm3d_solver_contract \
  package.path=/tmp/duct-case physics.nu=0.06 max_step=400
```

解析剖面测试生成前处理和求解配置，调用安装版程序。脚本核对 y 首尾格心两个 x-z 截面完全一致，检查格点无重复和缺失，汇总数值与解析均速、相对 L2 误差、横向速度均方根、平均密度与收敛阶。结果保存在运行目录的 `result.json`，临时截面在统计后删除。

```sh
python3 Benchmarks/SquareDuct/T14_square_duct.py \
  /path/to/exaflow/bin/exaflow /path/to/new-duct-run \
  --preprocess /path/to/exaflow/bin/exaflow_preprocess
```

`T14` 在 GPU 工作站运行 16／32／64 横向网格，并在 32 档比较 1／2／4 卡。它固定格点松弛时间 `τ=0.68`，随格距把 `physics.nu` 按 `dx`、`duct.force_y` 按 `dx²` 缩放。两种剖面误差需小于 2%，相邻两档收敛阶至少 1.5，多卡指标须一致且实际发生 MPI Halo 交换。2026-12-02 的二阶平衡态历史数据见 [validation_20261202.json](validation_20261202.json)；它验证当前恒定均匀体积力与壁面组合，不覆盖时空变化的体积力。

## Strack–Cook 稳态对照

在 T14 命令末尾增加 `--strack-cook` 并使用新输出目录。运行时间为默认值的三倍，使启动项的最大幅值相对稳态峰值低于 10⁻¹²。按 [Strack 与 Cook（2007），式 19、20 和图 2](https://doi.org/10.1002/fld.1437) 计算方管稳态解析速度及速度模相对 L2 误差。式 19 的双曲余弦比用非正指数求值，奇数项取至 1023。瞬态解析解从稳态解中减去尚未衰减的双正弦启动项，避免截断稳态级数尾部。

论文采用流向周期、半格回弹和均匀体积力。项目将流向旋转为 y，保持格点松弛时间 0.68，按分辨率缩放黏度和力。表中均速是同一档格心上的算术平均，L2 列按各格点速度模与稳态解析速度之差计算。论文在全部格点上统计，本测试利用流向均匀性，在首尾截面一致后对一个截面统计。三档等比网格在双对数坐标下拟合，斜率为首末误差比的以 4 为底的对数。没有使用原图数字化数据。

[稳态检查结果](strack_cook_20261213.json)

| 横截面 | 步数 | 数值均速 | 稳态解析均速 | 速度模相对 L2 |
| --- | ---: | ---: | ---: | ---: |
| 16 × 16 | 6000 | 0.008985020 | 0.009038564 | 0.559655% |
| 32 × 32 | 24000 | 0.004496972 | 0.004503672 | 0.140270% |
| 64 × 64 | 96000 | 0.002249038 | 0.002249883 | 0.035255% |

相邻两档收敛阶为 1.9963、1.9923，三档拟合阶为 1.9943。论文图 2 报告 1.9989。两者均接近二阶。仅比较收敛趋势，未复现原文每个采样点。

方管的强、弱并行扩展单列于 [SquareDuctScaling](../SquareDuctScaling/README.md)；本案例只承担解析剖面精度验收。
