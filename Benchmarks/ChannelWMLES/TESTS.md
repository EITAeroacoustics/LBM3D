# 湍流与 WMLES 测试选择

按[实施计划](IMPLEMENTATION.md)安排测试。以下命令适用于 V23 集成工作树。结果见[全细子步统计](WALL_WINDOW.md)、[实际剪切核算](WALL_SHEAR.md)和[平壁与无壁对照](FLAT_CONTROL.md)。

按改动影响选择验证目标，先跑可复现问题的最小案例。默认命令保留完整矩阵。合并前补足对应开发规则的必需项，未跑的项目单列。使用同一份源码的前处理和求解程序。更新脚本后重新编译两个支持批量执行的测试程序。

从仓库根目录运行，CPU 和 GPU 分别指向前处理构建和开启验证钩子的 CUDA 构建，SOLVER 指向生产求解器。仅执行本次需要的构建行。

```sh
python3 -B -m unittest Tests.Reviews.test_turbulence_reference Tests.Reviews.test_wmles_targets Tests.Reviews.test_wall_windows
cmake --build "$CPU" --target exaflow_preprocess lbm3d_preprocess_contract lbm3d_wall_events lbm3d_eb_package_contract
cmake --build "$GPU" --target exaflow lbm3d_solver_contract lbm3d_channel_wmles lbm3d_refined_surfel_contract lbm3d_wall_return_guard_contract
PRE="$CPU/exaflow_preprocess"
```

## 选跑

| 目的 | 脚本及位置参数 | 选项和保留条件 |
|---|---|---|
| 模型输入 | `Tests/Core/smagorinsky_inputs.py "$PRE" "$SOLVER"` | `--only models` 运行默认、显式层流、零和正系数。另有 `invalid`、`eb`、`sponge`。只检查 TGV 时跳过球体写包 |
| 平壁 | `Tests/Core/channel_wmles.py "$PRE" "$GPU/exaflow" "$GPU/lbm3d_channel_wmles"` | `impulse` 独立验证 4 层 × 3 种卡数 × 12 步。`budget` 检查 H36 的 1/4 卡逐步收支和 H8 的空闲 rank。另有 `input`、`aa`、`restart`。续算自动包含 1/2/4 卡 AA 第 1～4 步对照 |
| EB2 可见性 | `Tests/Preprocess/wall_sampling.py "$CPU/lbm3d_wall_events"` | `sphere` 包括两种偏移，另有 `corner`、`plane`、`oblique`、`slit`、`gap`。保留每类既有分辨率、1/2/4 进程、拒绝原因与跨分区摘要 |
| T71 反射与反馈 | `Tests/Preprocess/T71_eb_gpu.py "$CPU" "$GPU"` | `rest` 静水及反馈坏样本，`limiter` 强启动的奇偶限幅，`transport` 低速 1/2/10 粗步，`mapping` 复用 10 步参照并检查分区和坏工作表。限幅目标须开启反馈和正 Cs |
| T73 镜像与静压 | `Tests/Preprocess/T73_eb_reversal.py "$PRE" "$SOLVER" --wall-feedback` | `--only static` 仅非单位密度静水与采样支撑。反向来流和力矩对称需运行完整脚本 |
| 曲面续算 | `Tests/Preprocess/wall_feedback_restart.py "$CPU" "$GPU"` | `--only input` 检查输入，`--only restart` 检查模型身份、1→4 卡续算与反馈差异，省去普通包。两者都要时省略筛选 |
| 包和 GPU 约束 | `Tests/Preprocess/wall_guard_package.py "$CPU"` 或 `Tests/Preprocess/wall_guard_gpu.py "$CPU" "$GPU"` | 可用 `--only NonconvexSTL` 或 `--only FixedSTL`。改动共用算法时覆盖两种几何 |

多目标使用重复的 `--only` 合并同一脚本内的工作。以下三条分别用于输入、曲面和组合验证。

```sh
python3 Tests/Core/smagorinsky_inputs.py "$PRE" "$SOLVER" --only models --only invalid
python3 Tests/Preprocess/T71_eb_gpu.py "$CPU" "$GPU" --wall-feedback --smagorinsky-cs 0.16 --only rest --only limiter
python3 Tests/Preprocess/wall_guard_gpu.py "$CPU" "$GPU" --sampled-suite
```

第三条合并带采样的跨分区包、分组约束和均匀响应检查。不再分别启动这三项。每种几何分别由 1、4、2 个进程写包，4、1、2 个进程读包。校验后只保留本次双进程包供两个 GPU 测试独立读取。无采样的保护包仍需单独检查。用完删除临时包，禁止跨候选缓存。

## 全细子步统计

使用新的空输出目录。只核对首步时选 `smoke`，检查回调与分区时加 `short` 和 `empty`。多目标在同一命令中选择，避免重复生成强启动包。进入完整阶段时省略 `--only`，直接跑全部目标。无需先跑以下示例再重复完整模式。

```sh
python3 Tests/Preprocess/wall_window_contract.py "$CPU" "$GPU" "$OUT" \
  --production "$SOLVER" --only input --only smoke --only short --only empty
python3 Tests/Preprocess/wall_window_contract.py "$CPU" "$GPU" "$LONG" \
  --only long --only general --only d48
python3 Tests/Preprocess/wall_feedback_window.py --all-fine --steps 200 \
  "$LONG/NonconvexSTL-0.1/left.log" "$LONG/NonconvexSTL-0.1/right.log"
```

- `input` 包括拒绝负例，提供 `--production` 才检查关闭测试钩子的程序。`smoke` 独立重算首 8 个子步。`short` 跑 9 组和关闭参考。`empty` 检查 3 个 rank 没有最细层块的情况。
- `long` 跑 5 条 200 粗步轨迹和 1→4 卡续算。需要全组合时加 `--full`。`general` 跑两种 0.02 的 STL。`d48` 使用 T33 输入单独生成 V23 包。
- 读取器默认比较同一案例不同分区的旧末步日志。`--all-fine` 接受同一轨迹按时间顺序排列的分段日志。使用测试驱动生成的 `WINDOW_CASE` 标识核对模型、程序、输入和 Manifest，保留 `CASE PACKAGE completed` 记录。禁止拼接不同分区的并行对照轨迹。

## 实际剪切核算

只检查阶段③时使用 `--only shear`。同时要对照阶段②全细步窗口时合并运行以下命令。两种选择都只需要开启测试钩子的 CUDA 构建和 CPU 前处理构建。

```sh
python3 Tests/Preprocess/wall_window_contract.py "$CPU" "$GPU" "$OUT" \
  --only shear --only smoke
```

- `shear` 每个几何只写一次临时包，FixedSTL 初速 0.02 跑 1 卡，NonconvexSTL 初速 0.10 跑 1/2/4 卡。各推进 1 粗步，8 个细步逐步读回接收格。四层末态沿用 T71 的内存 FIFO，在非凸体上逐字节比较。输出目录使用新路径。
- 单卡 `independent.log` 中 `WALL_SHEAR` 为按面片积分的剪切，`WALL_FEEDBACK` 为请求与截留，`WALL_CONSTRAINT` 为原始路径回放，`WALL_REACTION` 对照总反作用。旧态 `step=k` 对应 `WALL_READBACK completed=k+1`。多卡比较逐步读回摘要及粗步载荷六分量。
- 组合 `smoke` 直接复用非凸体单卡独立核算，再对照 1/2/4 卡窗口。静止场和非法采样另用 T71 的 `--only rest`。日常长程继续使用窗口摘要，无需逐面片读回。

### 补充选测规则

[WMLES 规则](../../Tools/wmles_regression.py)支持单独核对登记的测试路径，也可用 `--plan` 读取相同路径的[通用选测计划](../../Tools/regression_selection.md)。它将 `additional.wmles` 展开为对应的模型专项，保留共享源码触发的核心测试。未映射项保留并返回 2。对三个未筛选的带采样任务仅安排一次 `wall-sampled-suite`，保留 `covered` 对应关系。已指定形状时不自动合并。

```sh
python3 Tools/wmles_regression.py --paths Tests/IBM/WallLiveAudit.H Tests/Preprocess/wall_window_contract.py
```

`window-unit` 对应本页单元测试，`window-replay` 用已存日志核对两种读取方式，`wall-window` 对应全细子步驱动。`wall-events` 需要按修改的事件类型核对其他受影响的反射和回放分支。选测清单不证明测试已通过。

## 曲面采样敏感性

`wall-sensitivity` 使用 [wall_sensitivity.py](../../Tests/Preprocess/wall_sensitivity.py)。CPU 和 CUDA 验证构建均开启 `LBM_ENABLE_TEST_HOOKS=ON`。编译 CPU 的 `exaflow_preprocess` 和 CUDA 的 `lbm3d_refined_surfel_contract`。每条命令使用新的输出目录。对同一修改按需选择一条小算例命令，避免重复跑基准。

```sh
python3 Tests/Preprocess/wall_sensitivity.py "$CPU" "$GPU" "$PAIR" --only corner --first fallback
python3 Tests/Preprocess/wall_sensitivity.py "$CPU" "$GPU" "$SMALL" \
  --only rest --only corner --only sphere --only coarse
python3 Tests/Preprocess/wall_sensitivity.py "$CPU" "$GPU" "$LARGE" --only d48
```

- 默认运行全部五类。同一算例自动保留基准。单个 `--only` 可以重复指定兼容的 `--first`。可用 `--device` 选择一张卡。静水与 D48 只比较默认和 2.5h，非凸强启动另外比较 1h、2h、局部回退。两种球体网格以 0.25 为共同名义采样距离，比较重叠的物理时间。
- 仅 CPU 验证版在进程启动时允许 `LBM_TEST_WALL_FIRST=1|2|2.5|fallback`。各 rank 使用同一环境。脚本主动清除继承值，按候选分别写入私有 V23 包。对照时只读基准包的采样计划。求解器没有对应输入键。试验包不能替换生产包或用于续算。生产前处理关闭测试钩子。
- 四层、单卡、一粗步。每个细步同时核对旧态插值、受限前后冲量、压力与反作用、下一物理态读回。扩展精度只用于 CPU 独立核算。保留简短日志、输入与程序摘要和 `result.json`，不保存三维场。检查 `WALL_SHEAR_FAILURE`、`WALL_REFERENCE` 和最终退出码。任何逐面超限均不得用面积平均抵消。普通多卡验算继续用 T71 和全细子步脚本。

已有带采样与壁面保护的 V23 包时，可先运行以下 CPU 单进程检查。只使用面片面积和接触沉积体积，按十进数量级列出 `WALL_CONTACT_SCALE`，无需读初态或启用 GPU。它用于定位，不按某个比值直接拒绝案例包。普通多进程包检查不启用该选项。

```sh
cmake --build "$CPU" --target lbm3d_eb_package_contract
"$CPU/lbm3d_eb_package_contract" package.path="$PACKAGE" test.wall_contact_scale=1
```

重新生成带采样的 V23 包后，D48 默认和优先 2.5h 均应通过首粗步的逐面检查。结果中 `peak_shear_error`、`peak_free`、`peak_normal` 分别记录实际剪切偏差、未受限偏差和法向泄漏的峰值。D48 两组原先都无限幅，脚本逐细步核对受限组数和截留量为零、最小因子为 1。非凸强启动仍按实际受限冲量验算。

完整核算后的 `REFINED_SURFEL_REJECTED wall_balance` 允许收齐同组对照，脚本将对应摘要存入 `rejected` 并返回失败。崩溃、超时和写包失败立即停止。参见[原始超差记录](WALL_SENSITIVITY.md)和[⑤.2 修正与复核](SMALL_FACETS.md)。

## D48 十粗步对照

选测名 `wall-d48`。CPU 和 CUDA 分开构建，均开启 `LBM_ENABLE_TEST_HOOKS`，CPU 另启用开发案例。沿用前文的 Python、MPI 和 Parallel HDF5 环境。需要四张可用 GPU 和一个尚不存在的输出目录。

```sh
cmake --build "$CPU" --target exaflow_preprocess lbm3d_preprocess_contract
cmake --build "$GPU" --target exaflow lbm3d_solver_contract lbm3d_refined_surfel_contract
python3 Tests/Preprocess/wall_d48.py "$CPU" "$GPU" "$OUT"
```

每种优先顺序只写一个临时 V23 包。按 1／4 卡各跑 10 个粗步，载荷、限幅窗和探针每粗步输出，终态 MPIO 断点按块比较后清理。用同一包再做一次四卡 `test.wall_bands=1` 重放，检查 80 个细步的分区统计和接收格读回。该模式只适用于每个反射组恰有一个面片的案例，不写全场 FIFO。脚本核对[⑤.2 参考数据](small_facets_20261215/results.json)，不能移除该依赖。

查看 `results.json`、`profiles.csv` 以及 `base`、`far` 下的 `fine.csv` 和 `bands.csv`。任一方案的接收格达到 Ma ≥ 0.3 时，保存两组诊断后返回失败。[本次记录](D48_WINDOW.md)中 `far` 触发此条件。单次重放日志的 `REFINED_SURFEL_PASS` 仅说明求解器结构和内部检查完成。

## 接收格响应

选测 `wall-receiver` 需要与 D48 对照相同的构建及 NumPy。另构建 CPU 目标 `lbm3d_eb_package_contract`。每次使用新的输出目录。独立测试运行 `python3 Tests/Preprocess/test_wall_receiver.py`。

```sh
python3 Tests/Preprocess/wall_receiver.py "$OUT" --cpu "$CPU" --gpu "$GPU"
```

已有 ⑤.4 稀疏记录时改用 `--replay "$RAW"` 替换两个构建参数。原始目录的 base、far 下含 links、trace 各分片、trace.log、receiver.cells、receiver.groups、receiver.steps，far 另含 hot 分片。脚本先核对完整轨迹，再保存 [⑤.4 结果](WALL_RECEIVER.md)。Ma 超限返回非零。归档 CSV 是紧凑结果，全新复现从已归档的坐标及⑤.3 摘要开始。

## 壁面能量收支

选测 `wall-energy` 与上节共用构建。只适用于当前 D48 无耦合单次反射的固定壁面。先跑 `receiver-unit` 和 `energy-unit`。每个诊断使用尚不存在的结果目录。若两项都触发，可在同一次前处理和推进中同步取样，能量脚本会重算⑤.4 的 19 方向、正性、因子与配对结果。首次定位和⑤.3 轨迹参考仍独立保留。

```sh
python3 Tests/Preprocess/test_wall_receiver.py
python3 Tests/Preprocess/test_wall_energy.py
python3 Tests/Preprocess/wall_energy.py "$OUT" --cpu "$CPU" --gpu "$GPU" --check-partition
```

常规复现省去 `--check-partition`，只跑默认 2 卡、优先 2.5h 4 卡。该选项复用 2.5h 的 V23 包追加 2 卡，复核跨分区的全窗收支与选定格次。若已有稀疏记录，沿用上节 `--replay "$RAW"`。逐步 `WALL_ENERGY` 与稀疏记录可以共用 trace.log，或将同输入、同分区的能量作业记录另存为 energy.log。两份日志都要匹配参考轨迹。分区复核另需 check 目录下 2 卡的合并记录。

检查 [⑤.5 归档](WALL_ENERGY.md)的两个 80 行细步表、448 行配对表及汇总。脚本在保存结果后执行接收格 Ma 门槛。当前 2.5h 在两个入口均应以 `D48 receiver Ma >= 0.3 in ['far']` 返回非零。不能忽略其他错误或将该反例记为通过。生产程序无需开启测试钩子。

## 长程及性能

- 平壁和曲面先通过短程限制、收支及跨卡测试，再进入物理试验。T71 的单卡逐细子步验证、生产日志的最后子步统计、完整粗步载荷分别判读。
- TGV 可用 `smagorinsky_decay.py --grids 128` 定位峰值偏移，完整网格研究仍用 64³、128³、256³。保留未达标项。正式 T16 保持 laminar/resolved 的原规模、重复和计时窗。
- 通道首先复现 H32 的目标层和对照层，固定物理采样高度后再跑 H48/H64。仅在扰动持续、质量和正性通过后开展长统计。按相同摩擦时间比较，至少覆盖末 10 个摩擦时间的 5 个窗。保留两壁应力、动量漂移和早期完整性检查。统计脚本分两次顺序读取完整日志，历史只保留标量与两壁应力，最后统计窗保留 FP64 剖面。
- 功能脚本使用按需显存。性能对照单独运行，确认实际资源独占。只有推进相关代码受影响时才安排对应扩展测试。测试调度时间不作为求解器单步时间。

## 平壁统计与无壁衰减

仅修改归约时，`flat-replay` 使用已有通道日志，`a5-decay` 使用对应的 TGV 日志复核。旧通道日志可复算抽样估计，不能恢复逐步壁应力。重跑时这两组试验均可关闭测试钩子。`PRE`、`SOLVER` 和 `GPU` 分别指向前处理程序、求解器和通道程序所在的构建目录，`OUT` 为临时结果目录。`MKM` 目录应含校验和匹配的 `chan590.means`、`chan590.reystress`，`DNS` 指向 T07 的参考表文件。

```sh
mkdir -p "$OUT"
pilot="$GPU/lbm3d_channel_wmles"
d=Benchmarks/ChannelWMLES
python3 Tests/Core/channel_wmles.py "$PRE" "$SOLVER" "$pilot" --only impulse --only budget
for layer in 5 3
do
  "$pilot" channel.half=32 channel.layer="$layer" channel.steps=400 channel.interval=1 \
    channel.box_mode=1 channel.asymmetric=1 channel.integrate_stress=1 \
    amrex.the_arena_init_size=0 > "$OUT/short$layer.log"
done
python3 "$d/statistics_window.py" --check-impulses "$OUT/short5.log" "$OUT/short3.log"
```

长程按 [H、L 和时长](FLAT_CONTROL.md)逐项选择。以下用 H32/L5 演示。每个摩擦时间为 250H 步。`channel.integrate_stress` 只用于通道试验，默认关闭，与 `channel.contract=1` 互斥。每次统计只运行一个采样层。

```sh
H=32 L=5 duration=60
log="$OUT/h${H}l${L}.log"
"$pilot" channel.half="$H" channel.layer="$L" channel.steps="$((250*H*duration))" \
  channel.interval=100 channel.box_mode=1 channel.asymmetric=1 \
  channel.integrate_stress=1 amrex.the_arena_init_size=0 > "$log"
python3 "$d/statistics_window.py" --history "$log" > "$log.windows"
python3 "$d/compare_mkm.py" "$MKM" "$log.windows" > "$log.full.json"
python3 "$d/statistics_window.py" --history --through 20 "$log" > "$log.early"
python3 "$d/compare_mkm.py" "$MKM" "$log.early" > "$log.matched.json"
```

`--through 20` 以第 20 个摩擦时间为终点，只统计第 10～20 个时间的剖面，仍会检查整份日志的记录连续性和有限性。恰好 20 个摩擦时间的日志只需归约一次。窗口端点的 `CHANNEL` 动量与 `CHANNEL_WALL` 请求分开记录，详见[收支定义](FLAT_CONTROL.md#平壁收支)。

```sh
python3 Benchmarks/TGV3D/smagorinsky_decay.py "$PRE" "$SOLVER" "$DNS" "$OUT/tgv128" --grids 128
python3 Benchmarks/TGV3D/smagorinsky_decay.py "$PRE" "$SOLVER" "$DNS" "$OUT/dense128" --grids 128 --cadence-divisor 5
```

诊断间隔默认取 12、25、50 步，分别对应 64³、128³、256³。`--cadence-divisor` 必须整除所选间隔。加密日志还会按原间隔改变取样起点，保留首步和末步，生成 `peak_by_offset`。这项离线检查不覆盖 T07 指标。完整三档省略 `--grids`，各档使用独立初态包，同档两种模型共用一次前处理。核对 `result.json` 的数值与历次限值，进程正常退出只说明计算完成。64³ 的负分布会导致脚本最终非零退出，保留故障记录。

## 2026-12-15 初轮复核

集成分支 `558d810` 加本轮测试改动。前处理采用 MPI/OpenMP，CUDA 验证构建开启测试钩子，FP32 偏差存储。新旧脚本调用同一份支持单项和批量输入的测试程序。工作站有 4 张 V100 32 GB，未确认独占。下表为各运行一次的脚本总时间，含启动和 I/O，只用于估算测试成本。

| 完整目标 | 原脚本 | 调整后 | 等价性检查 |
|---|---:|---:|---|
| 平壁通道 | 59.55 s | 41.68 s | 冲量部分由 12 次 MPI 启动降至 3 次。按卡数和层号对齐后，12 条冲量结果及 4 个 AA 摘要一致，奇偶续算和输入拒绝均通过 |
| EB2 可见性 | 56.74 s | 26.13 s | 51 次 MPI 启动降至 3 次。去除批内编号后，17 组几何的全部摘要及分区计数一致 |

`/usr/bin/time` 报告的最大 RSS，通道从 749700 增至 751088 KiB，可见性从 854700 增至 869752 KiB。该值仅描述进程峰值，不能推算整机或显存用量。

带采样的两种 STL 联合检查通过，前处理由 10 次减至 6 次。无采样另查了 NonconvexSTL 的保护包和 GPU 约束。T71 反馈以 Cs=0.16 分两次覆盖全部目标，限幅单项 23.03 s，其余三项合跑 85.25 s，共 15 个来流、步数与卡数组合。最后一个细子步中，1/2/4 卡均报告 3504 组中 2 组受限，请求量及截留量在容差内相符。A5 输入、T73 反馈和 32 块的 1→4 卡曲面续算通过。

另用本地合成 H32 日志检查统计脚本。48 万步、每 100 步一帧、每帧 64 行剖面，共 307200 行。开启 `--history` 后，新旧 JSON 逐字节一致，单独 Python 进程最大 RSS 从 198.14 降至 28.78 MiB。该试验只验证统计处理。未运行长程物理验收或 T16。
