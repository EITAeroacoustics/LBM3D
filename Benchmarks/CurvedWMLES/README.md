# 固定 EB2 曲壁 WMLES

使用生产程序 `exaflow`，设置 `wall.model = eb_wmles`。默认曲壁 Spalding，可选 `wall.law = pge`。两者共用 EB2 几何、入射收集、共享牵引和 J 高阶矩再入射。旧版普通反射和平壁通道的默认设置保持原义。

- [合并主线后的复验记录](merge_check.md)
- [生产求解器球体长时程对照，D48、D72、D96 至 Ut/D=75](long75/README.md)
- [用户输入、壁面输出和断点](wall_io.md)
- [生产程序单卡、双卡与跨卡续算验证](production_results.md)
- [原 J 独立验收及载荷局限](j_acceptance.md)

## 复验

在工作站加载项目运行环境，限定两张可用 GPU。生产验证需要既有的四层 D48 匹配球体包，使用关闭测试钩子的构建。以下示例中 `$src`、`$gpu`、`$test` 均为绝对路径，输出目录必须是新的。

```bash
python3 -B "$src/Benchmarks/CurvedWMLES/production_check.py" d48/package production-new --solver "$gpu/exaflow"
```

[生产复验脚本](production_check.py)逐块读取有效 AA 记录，按全局块号核对摘要，按面元编号比较 HDF5。省略 `--solver` 时只回读既有输出。加 `--reference` 指向含 `fixed-spalding-D48`、`fixed-pge-D48` 的原 J 记录目录可比较旧载荷。

[独立试验脚本](j_fixed.py)使用开启测试钩子的构建。工作目录须有对应的 `d48`、`d72`、`d96`，各目录含 `test.inputs` 与 V24 包。可用 [fixture.py](fixture.py) 的 `--matched` 生成对应前处理输入，再用 CPU 验证程序写包。

```bash
python3 -B "$src/Benchmarks/CurvedWMLES/j_fixed.py" 96 --law pge --startup-ranks 2 --solver "$test/lbm3d_refined_surfel_contract"
```

`--startup-ranks 1` 或 `2` 检查至 Ut/D=1 的每层每步。省略该选项运行原单卡 Ut/D=25 的快照和统计窗。省略 `--solver` 只复核已有记录。压力、阻力和噪声仍待独立物理验收。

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
