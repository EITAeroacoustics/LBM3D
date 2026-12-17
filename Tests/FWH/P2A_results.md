# P2-A 人工参考验收记录

2026-12-17，分支 codex/exaflow-fw-h，基线 7805de2794ec652fb6a0f3ff13cf0cb3178e8259。**P2-A 通过**。只验证人工几何、编码场、解析参考及试验内部运动学。尚未实现或验收 XDMF 与 HDF5 生产文件对、独立生产回放、MPI 续写、真实转子推进或远场积分。

## 环境及复现

本地工作站 a-Default-string，Linux，Python 3.10.12，单 CPU 进程，CUDA_VISIBLE_DEVICES 为空。下列命令从仓库根目录执行。第一项使用标准库，选测器不自动运行作业。全套项目单测使用工作站的 NumPy 和 h5py 环境。

```bash
python3 -B -S Tests/FWH/check_p2a.py
python3 -B Tools/plan_regression.py --base exaflow-core-baseline-20261215 --explain
python3 -B -m unittest discover -s Tests/Reviews -p 'test_*.py'
python3 -B Tools/check_module_boundaries.py
```

本次均退出 0。原工作区两份新 CSV 未映射，计划返回 2。补入选测规则并创建参考脚本和数据后，8 个关联路径合并为一次 fwh-p2a，未选择其他 88 项调度任务。历史清单走本地核对。选测规则单测首次检查时引用了三个还未创建的脚本，待文件齐备后 34 项通过，包含在项目的 175 项通过中。风格检查覆盖 5 个 Python 文件。未修改生产代码，不启动求解器或四卡测试。

## 结果

主样例每帧有 6 + 6 + 4 + 8 个面元，共 4 帧 96 条，五个 FP64 分量净载荷 3840 B。附加共享区域桨毂后为 112 条、4480 B。主例场值逐项一致。更换声明顺序、反转面元列表、将参考和采样时刻同时平移 10 均不改变身份对应。用空目录重新导出时两份文件与入库候选逐字节一致。

逐分量误差为绝对差除以 max(1, |参考|)，门槛 1e−12。下表给出各区域最坏位置，分量从 0 起。零误差时列举首个记录。

| 区域 | 指标 | 面 | 面元号 | 绝对步 | 分量 | 最大误差 |
|---|---|---|---:|---:|---:|---:|
| fixed | 顶点 | envelope | 0 | 2 | 0 | 0 |
| front | 壁速 | hub | 3 | 2 | 1 | 1.4988010832439613e−15 |
| rear | 壁速 | rear_blades | 0 | 6 | 2 | 1.4842588513496406e−15 |

R01/R02 手算点最大误差 1.924e−16，质心 3.051e−16，面积 5.552e−17，法向 9.993e−16，壁速法向投影 1.273e−15，绝对流速 2.221e−16。另以独立内存副本分别修改面元编号、反转顶点绕序、重复时间步、反转后桨角速度、倒置后桨字段行。五项均触发判据。未将这些试验输入写入生产路径。

## 候选摘要

在仓库根目录按以下顺序执行 sha256sum 并将输出交给 sha256sum，所得清单摘要为 `26f2044adc389bf048dee6a746e4124db7cc2aa18c071c58bf9628150445ad0c`。台账、说明及本报告不参与自身引用的输入摘要。

```text
4dc1233a535f73df3e40ea3d3f9db2b9865e21cf17d8a06d1acbf03e55d42599  Docs/fwh-task.md
9dcd99e7058ad91e39423a9ea2872d51e6175f3fe45d063fa8b40ff3feb0e258  Docs/fwh-handoff.md
56ad280568f501e5919486a48b34b7ec5258fef0faf7415747cd9d3ed8fbf95d  Source/SurfaceSampling.md
b3d4faf9fd8d2384a6f2d0d9a24ba203d7daff1bfec0c78f5c89063d4a8cdedf  Tools/plan_regression.py
df3eec1e600cd0fbf68a01e7c5cfff42a4cf034a88c62eae06e39edc6d8e188c  Tools/regression_selection.md
b581511416c58d29884f6d2a625b89488fa53a16d0aa0a4f8fcef6133899a989  Tests/Reviews/test_plan_regression.py
84e1dc8f6a5bd385fc37bb21462bd5193f466c74f2a600a9fbe0724562806ac5  Tests/FWH/p2a_fixture.py
bb2c5edbfed2e6b48824a4ec3232d2c83b2f93c26c03899c555177351aadf6d3  Tests/FWH/p2a_reference.py
693f4c054031072c0b432135d835548161bf6280d1a7dea47430c8a21c4c7801  Tests/FWH/check_p2a.py
4a2a92fe0ac8721195bf5e5ddbd945ef37c94ca25dc0d108c90e80d78dabf8d7  Tests/FWH/reference/dual_rotor.json
24491dbe93ac7800d6a6807e4f1a832bbd72e4c945dd175f0dacdcd808e181a6  Tests/FWH/reference/analytic.jsonl
```

仅清理本次初版临时输出和复导副本，按目录逻辑大小合计 92989 B。文件系统剩余空间约 853 GiB。未创建全场输出或编译产物。保留[主例和解析表](README.md)、候选脚本和紧凑验证记录，供 P2-B 使用。
