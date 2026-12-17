# FW-H 历史试验复现

2026-12-17 按[测试分级](README.md)移出五份独立试验脚本。原始脚本、算法和当时的命令均由标签 `lbm3d-fwh-20261217` 固定。工作区保留各项记录和原始指标。历史试验不参加当前候选的例行调度。

需要追溯时，使用定版源码包，或按[定版说明](FINAL.md)在独立目录恢复配套基底和模块。运行前校验原候选。仅查阅脚本可从项目根目录执行下列命令，替换末尾文件名即可。

```bash
git show lbm3d-fwh-20261217:Tests/FWH/check_interface.py
```

## check_interface

[交界处候选比较](Interface.md)包含 32 支撑、不同数量最小二乘支撑的精度与通信对照。现行 WLS-8 回归使用 [seams](check_seams.py) 和 [composite](check_composite.py)。

## check_positive

[权重非负性与支撑比较](Positive.md)需要同一标签的 check_interface.py。生产模板仍独立检查权重、一次矩及实际跨层采样。

## check_amr_pulse

[跨界传播研究](AMRPulse.md)保留逐档数据和四级指标。采样面跨层回归继续执行。声学方法变化时按 [R4](R4_validation.md) 做联合验证。

## compare_derivatives

[抽帧对照](../../Acoustics/README.md)和[原始数据](derivatives.json)保留。二阶、四阶时域与直接频域的生产验证继续执行。

## read_package

[首版四面型样例](../../Docs/FWH/history/FW-H接口冻结记录.md)是单块设计试验。现行案例包以[生产读包检查](check_package.py)为准。
