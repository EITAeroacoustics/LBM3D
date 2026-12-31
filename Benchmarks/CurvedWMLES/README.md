# 固定 EB2 曲壁 WMLES

使用生产程序 `exaflow`，设置 `wall.model = eb_wmles`。默认曲壁 Spalding，可选 `wall.law = pge`。两者共用 EB2 几何、入射收集、共享牵引和 J 高阶矩再入射。旧版普通反射和平壁通道的默认设置保持原义。

## EQ3 均匀轴向来流的开口选型

本支线固定三阶平衡态 EQ3。速度入口和定压力出口各保留下表中的唯一实现。当前范围为均匀、垂直入射的低马赫来流，入口指定 `(U, 0, 0)`，与定密度出口相对，横向周期，初态与来流匹配。无吸收层时优先评估计算稳定性。

| 边界 | 当前选择 | 依据 |
| --- | --- | --- |
| 进口 | 局部正则化定速度入口 `local_regularized_velocity` | 用本格 14 个已到达方向确定密度，再重建非平衡应力。保持旧出口的五组对照中，观察窗内的同步超限全部消失。[入口对照](velocity_limit.md#对照结果) |
| 出口 | 配矩修正定压力出口 `moment_corrected_pressure`，密度反馈系数保留 1/5 | 保持同一正则化入口时，D48 至 D96 五组已测的出口主导短波切向 RMS 降低约 98% 至 99%。此实现以面内九个方向取矩，重建出口速度后以给定密度写入 EQ3。[出口对照](outlet.md#同输入球算例实测) |

[Smagorinsky LES 与 Type II 缓冲](les_sponge.md)记录正强度格点和普通格点的松弛策略、质量收支及固定侧面远场的 D48 对照。案例仍使用 `velocity_inlet` 与 `density_outlet`，见[六面边界](../../Examples/InputNames.md#六面边界)。

- [合并主线后的复验记录](merge_check.md)
- [生产求解器球体长时程对照，D48、D72、D96 至 Ut/D=75](long75/README.md)
- [用户输入、壁面输出和断点](wall_io.md)
- [生产程序单卡、双卡与跨卡续算验证](production_results.md)
- [原 J 独立验收及载荷局限](j_acceptance.md)

## 原速球体长时程限制

[定密度出口专项](outlet.md)继续使用正则化入口。从旧出口切换时须用原包初态重算。以下入口复测采用当时的密度出口。

使用局部正则化入口后，[五组同题复测](velocity_limit.md#对照结果)在各自窗口未见同步越限。原速 D48 PGE 的逐层全时程也未越限。降速只复测至 120000 步，阻力、压力和声学仍需独立验收。使用新入口须从案例包初态重算。以下保留原外推方法的失败记录。

**原外推入口在 Ut/D=303 内未满足 Ma < 0.3。** 下表来自 `4d045433` 的 V25 双卡生产程序。每个粗步收尾检查未被细层覆盖的复合状态。列中的次数按越限粗步计，每步只定位全局最高格。正常退出、守恒残差合格和断点可续算均不能替代这个判据。

| 最细直径格数 | 壁面律 | 粗步数 | 首次同步越限步 | L0 / L3 次数 | 最高 Ma |
| --- | --- | ---: | ---: | ---: | ---: |
| 48 | PGE | 18180 | 8190 | 65 / 79 | 0.320113 |
| 48 | Spalding | 18180 | 8190 | 62 / 251 | 0.320078 |
| 72 | PGE | 27270 | 9624 | 69 / 59 | 0.326265 |
| 96 | PGE | 36360 | 9421 | 318 / 193 | 0.359435 |

四组在 Ut/D=75 内均无同步越限。D96 在该窗口结束后仅 421 个粗步便越限。全部 L0 峰值都在速度入口内侧 `i=2`。D48 PGE 单卡、双卡从第 13635 步续算至 13643，复现同一入口峰值和逐块相同的 AA 状态。无球单层开口对照也能放大横向扰动，但单模态对照未单独越限。近壁峰值既见于切格，也见于参与壁面修正的全流体格。仅改变壁面律或提高分辨率不能保证通过。

同步记录无法排除中间子步越限。D48 PGE 单卡逐层核查中，L3 首次越限在子步 65516，早于第 8190 粗步收尾四个子步。L3 共 649 个子步越限，其中 570 个在两次同步之间。L1 和 L2 未发现越限。逐层检查包含被覆盖的父格，不应直接拿各层极值代替复合极值。D72 只有部分逐层记录，D96 未做全程逐层检查。跨网格对比仅限同步记录。

复现时使用 [fixture.py](fixture.py) 的 `--matched` 和对应格数，保持默认原速、横向周期及尾流扰动。四层球体直径 12，来流速度 0.1，Re=100000。生产输入取 `fluid.kinematic_viscosity = 0.000012`、Smagorinsky 系数 0.16、表中壁面律和总步数，`log.metrics_interval_steps = 1`。独立核查使用测试构建的 `lbm3d_refined_surfel_contract`，只取日志时设置环境变量 `LBM_REFINEMENT_FIELD_FIFO=/dev/null`。必须覆盖夹具 `test.inputs` 中按 Re=250 生成的黏度，使用 `physics.nu=0.000012 test.incident_return=j test.wall_law=pge test.isolate_solid=1 test.rest_solid=1 test.wall_audit=1` 并指定 `test.steps`。保留原始失败记录，不能将降速工况的结果外推到原速。

### 降速后保持高 Re 的长时程限制

**原外推入口降速后仍有越限。** D48 四层 PGE 双卡长时程试验中，来流速度降至 0.05，扰动幅值为 0.005，运动黏度取 0.000006，保持 Re=100000。每个粗步记录复合极值。第 119688 步首次同步越限，L0 格点 `(2,18,47)` 的 Ma 为 0.301248。连续三步越限，三步最高为 0.302366。监控程序终止运行，末条步记录为 119706，计划的 469260 步未完成。

该记录来自 V25 生产程序（可执行文件 SHA-256 前缀 `07e2d0b77e22`）。夹具的降速默认黏度 0.0024 对应 Re=250。该工况完成的 513540 步仅用于观察软件运行和资源占用，不能据此认定高 Re 长时程通过。

## 复验

在工作站加载项目运行环境，限定两张可用 GPU。生产验证需要既有的四层 D48 匹配球体包，使用关闭测试钩子的构建。以下示例中 `$src`、`$gpu`、`$test` 均为绝对路径，输出目录必须是新的。

```bash
python3 -B "$src/Benchmarks/CurvedWMLES/production_check.py" d48/package production-new --solver "$gpu/exaflow"
```

[生产复验脚本](production_check.py)核对第 5、12 步断点的发布标记、断点头摘要、逐层步号和时间步长。末档按全局块号核对有效 AA 字节摘要。壁面按面元编号比较 HDF5，检查 XDMF 和 HDF5 帧时钟和 Mixed 点单元连接。省略 `--solver` 时只回读既有输出。加 `--reference` 指向含 `fixed-spalding-D48`、`fixed-pge-D48` 的原 J 记录目录可比较旧载荷。

常规运行逐步核对复合极值，续算按绝对步号检查。关闭周期指标的静默和自定义运行只核对末步。每条记录均须有限，密度与分布为正，且 `0 ≤ Ma < 0.3`。独立逐层报告对有限越限保留失败状态，供原始对照复查。生产正例及 J 回放均拒绝 Open MPI 异常退出、未同步终止和 PMIx 终止等待超时记录。

[独立试验脚本](j_fixed.py)使用开启测试钩子的构建。工作目录须有对应的 `d48`、`d72`、`d96`，各目录含 `test.inputs` 与 V25 包。可用 [fixture.py](fixture.py) 的 `--matched` 生成对应前处理输入，再用 CPU 验证程序写包。

```bash
python3 -B "$src/Benchmarks/CurvedWMLES/j_fixed.py" 96 --law pge --startup-ranks 2 --solver "$test/lbm3d_refined_surfel_contract"
```

`--startup-ranks 1` 或 `2` 检查至 Ut/D=1 的每层每步。启动段须保留原输入、J 平面参考、完成记录及各秩退出行。回放核对输入、实际秩数、四层步号和物理时钟。省略该选项运行原单卡 Ut/D=25 的快照和统计窗。省略 `--solver` 只复核已有记录。压力、阻力和噪声仍待独立物理验收。

## 历史对照

下列报告、图表和 JSON 仅用于追溯。文中的旧命令、试验开关和归档文件名对应当时的源码。原始 CMake、Source、Tests、Benchmarks/CurvedWMLES 及逐文件清单保存在资料目录 `ExaFlow-CurvedWMLES-J-19b69947-T63MEJZu`。工作站专项目录 `j-production/pre-production` 也保留了原构建源码。现行求解器和验证程序均不再提供候选再入射算法。

- [EB2 全矢量压力求积与独立摩擦](vector_results.md)
- [法向冲量、碰撞与切向增速](normal_results.md)
- [实际碰壁位置的压力和法向动量联合重构](contact_results.md)
- [同面元多接收格联合再入射](joint_results.md)
- [D96 方向追踪与再入射试验](flight_results.md)
- [EB2 入射收集和再入射重构审阅](incident_results.md)
- [真实入射通量与曲壁速度超限](support_results.md)
- [面元加权再入射、摩擦施加和 PGE-WM](facet_results.md)
- [逐面元剪切响应和相邻两步取样](response_results.md)
- [峰值格逐步动量变化与配对交换](impulse_results.md)
- [启动期峰值格定位](peak_results.md)
- [取样层和面元法线](alignment_results.md)
- [剪切转向和局部动量分配](reversal_results.md)
- [入射分布、取样压力和剪切方向](traction_results.md)
- [局部质量与法向动量试验](split_results.md)
- [球面轴向冲量分解](ring_results.md)
- [解析通道、返回分布与全固体格隔离](channel_results.md)
- [外层采样、反射冲量和网格试验](outer_results.md)
- [独立壁面律和再入射试验](eb2_return.md)
