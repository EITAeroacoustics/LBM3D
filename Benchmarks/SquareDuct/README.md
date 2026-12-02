# Strack–Cook 方管体积力案例

方管沿 y 周期，x、z 四壁为半格无滑移回弹，并施加恒定 y 向体积力。前处理案例定义把 `duct.force_y` 写入 `CaseDefinition::uniform_body_force.y`，初始速度为零；通用求解器使用 Guo 力项及半步动量修正。

```sh
build/lbm3d/lbm3d_preprocess Benchmarks/SquareDuct/inputs_duct_32 \
  case.kind=square_duct package.path=/tmp/duct-case
build/lbm3d/lbm3d /tmp/duct-case/inputs \
  package.path=/tmp/duct-case max_step=400
```

解析剖面测试脚本只调用这两个程序。求解器按需输出一个宏观场截面；脚本在 Python 中计算瞬态和稳态速度剖面的相对 L2 误差、横向速度均方根与平均密度，然后删除截面文件。

```sh
python3 Benchmarks/SquareDuct/T14_square_duct.py \
  build/lbm3d/lbm3d /path/to/new-duct-run \
  --preprocess build/lbm3d/lbm3d_preprocess
```

`T14` 在 GPU 工作站运行 16／32／64 横向网格，并在 32 档比较 1／2／4 卡。它固定格点松弛时间 `τ=0.68`，随格距把 `physics.nu` 按 `dx`、`duct.force_y` 按 `dx²` 缩放。两种剖面误差需小于 2%，相邻两档收敛阶至少 1.5，多卡指标须一致且实际发生 MPI Halo 交换。2026-12-02 的验收数据见 [validation_20261202.json](validation_20261202.json)；它验证当前恒定均匀体积力与壁面组合，不覆盖时空变化的体积力。

## 轴向分区扩展测试

`T16` 分别以目标 1／2／4 rank 并行前处理，检查案例包中每个 rank 恰好拥有连续的 y 向 slab，并要求求解器采用该推荐映射。强扩展固定 `N × 4N × N` 全域；弱扩展每卡固定 `N × N × N`，只沿 y 增加全域长度。两种模式均保持方管截面、格距、黏度和体积力不变。脚本只计入 10 步预热后的 50 步完整推进，每种卡数交错重复三次。

```sh
python3 Benchmarks/SquareDuct/T16_square_duct_scaling.py \
  build/lbm3d/lbm3d /path/to/new-duct-scaling \
  --preprocess build/lbm3d/lbm3d_preprocess --grid 128
```

可用 `--mode strong --grid 256` 或 `--mode weak --grid 512` 分开测试。32 GB 卡上的 `N=512` 强扩展单卡基线仅分布函数有效区就约需 40.8 GB，因此该档只用于弱扩展。案例包位于测试目录下的临时子目录，结束后删除；日志与 `result.json` 保留。若 AMReX 自动映射没有形成 y 向 slab，脚本在计时前报错，不改变求解器的分区策略。

2026-12-02 在四张 V100 32 GB 卡上，三次交错重复的中位结果如下。时间单位为毫秒／步；强扩展效率为 `t1/(P·tP)`，弱扩展效率为 `t1/tP`。原始单次计时、二进制与输入哈希、块映射和日志哈希见 [扩展记录](scaling_20261202.json)。

| N | 模式 | 1 卡 | 2 卡 | 4 卡 | 2 卡效率 | 4 卡效率 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 128 | 强扩展 | 3.8323 | 2.1716 | 1.2166 | 88.24% | 78.75% |
| 128 | 弱扩展 | 1.1283 | 1.1987 | 1.2053 | 94.13% | 93.61% |
| 256 | 强扩展 | 30.7163 | 16.1712 | 8.4532 | 94.97% | 90.84% |
| 256 | 弱扩展 | 7.7494 | 8.4721 | 8.4684 | 91.47% | 91.51% |
| 512 | 弱扩展 | 60.8669 | 63.7410 | 64.3648 | 95.49% | 94.57% |

该方管初始条件与驱动力沿 y 均匀，计时反映当前周期轴向分区、壁面处理与紧凑 Halo 的成本；不能替代含流向结构的三维流动物理验证。
