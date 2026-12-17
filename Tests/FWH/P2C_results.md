# P2-C 独立 CPU 回放验收

2026-12-17，本地工作站 a-Default-string，Linux，Python 3.10.12，NumPy 1.26.4，h5py 3.12.1，HDF5 1.14.4。单进程，OpenBLAS 和 OpenMP 均限一线程，GPU 可见列表为空。候选 `7805de27 + f3e39c275241022efdf0a72d2916aa26f5aaf1adc095a9e529f65ad3e5956905`。

## 独立运行

```bash
python3 -B Postprocess/FWH/replay.py Tests/FWH/sample/fwh.xdmf
python3 -B Tests/FWH/check_p2c.py
```

第一行只需要[独立模块](../../Postprocess/FWH/replay.py)、Python 依赖和文件对。第二行使用外部参考核验，临时目录退出时清除。入口程序只读，完整成功后输出 JSON。[调用示例](README.md#p2-c-独立-cpu-回放)已实跑。

| 检查 | 实测 |
|---|---|
| 区域与运动 | fixed 静止，front、rear 均绕 +x，中心分别为 (2,3,4)、(6,3,4)，角速度分别为 π/2、−π，初相分别为 0、π/2，参考时刻均为 0 |
| 面元 | envelope、wall、front_blades、rear_blades 分别为 6、6、4、8，前两面共用静止运动 |
| 共用时间 | 步 2、4、6、8，对应时刻 0.5、1、1.5、2 |
| 场值 | 每组 96 个样本，480 个 FP64 分量与解析表按面名、绝对步和面元号逐位一致 |
| 参考几何 | 顶点、面元编号、Mixed 连接精确一致。质心、法向及面积最大分量误差为 1.4402893292434462e-16，按 max(1, 参考绝对值) 归一，限值 1e-12 |

独立脚本复制到临时目录，文件对搬至另一空目录，从第三个目录启动。逐项反转 HDF5 的 Regions 和 Surfaces 声明，重开文件确认枚举次序确实改变。XML 模式逐帧轮换网格顺序。组合模式同时改三种顺序，并将 HDF5 改名为 `data renamed.h5`、更新 XML 引用。五组完整 JSON 都与原件一致。

**样例逻辑内容 SHA-256** 为 `757957d68753d243a7de0df23e12fbaba3ca447f0b9d998a9a1a6c2b7e850078`。摘要覆盖元数据、运动、稳定排序的面属性与几何、时间索引、段首标志和逐帧场值。数组计入类型、形状和原始字节。文件名和声明顺序不参与摘要。单独改变末帧后桨最后一个面元的速度 z 分量，摘要随之变化。此摘要用于与已知样例比较，不提供文件真实性认证。

## 实读与故障注入日志

```text
PASS relocated 96 samples, max geometry error 1.4402893292434462e-16
PASS regions 96 samples, max geometry error 1.4402893292434462e-16
PASS surfaces 96 samples, max geometry error 1.4402893292434462e-16
PASS xml 96 samples, max geometry error 1.4402893292434462e-16
PASS combined 96 samples, max geometry error 1.4402893292434462e-16
REJECT invalid Metadata or TimeIndex locator
REJECT row 0: front_blades: inconsistent XML binding
REJECT row 0: duplicate grid envelope
REJECT row 3: invalid DataItem for fwh.h5:/Surfaces/envelope/Fields/00000003/velocity
REJECT row 2: invalid or inconsistent time
REJECT invalid Metadata or TimeIndex locator
REJECT front_blades: field count differs from committed_count
REJECT row 3: /Surfaces/front_blades/Fields/00000003: bad field list
REJECT /Metadata@complete: expected 1
REJECT row 2: invalid step or missing sample
REJECT invalid first segment
REJECT /Surfaces/front_blades: inconsistent motion link to front
REJECT /Regions/front/Motion: non-unit axis
REJECT /Surfaces/front_blades/Geometry: invalid surfel_id order
REJECT /Surfaces/front_blades/Geometry/connectivity cell 0
REJECT row 3: /Surfaces/front_blades/Fields/00000003/velocity: expected <f8 (4, 3), got float64 (4, 2)
REJECT row 3: /Surfaces/front_blades/Fields/00000003/density: nonfinite
REJECT row 3: /Surfaces/front_blades/Fields/00000003/density: missing or indirect link
PASS P2-C 757957d68753d243a7de0df23e12fbaba3ca447f0b9d998a9a1a6c2b7e850078
```

P2-A 解析检查及 P2-B 双 ParaView 读取器复跑通过，审查单元测试 177 项通过。未修改原文件对。P2-C 只读已完成的 V1 无量纲归档，按帧迭代，内存包含全部参考面和当前场值。未验收运动还原、声学积分、MPI 续写或大规模资源上限。

## 候选清单

下列清单按 UTF-8 和末尾换行计算摘要，文档台账和结果本身不参与。

```text
ff71050edf1c9e0bb42b256ba53c84d43317d57e516e7e1e9b8cce2f515d8804  Postprocess/FWH/replay.py
f15cb766f0f0ecb6aa0c1a74db61ab1adf4e21890f2b17d48ed0d903015a2142  Tests/FWH/check_p2c.py
bb2c5edbfed2e6b48824a4ec3232d2c83b2f93c26c03899c555177351aadf6d3  Tests/FWH/p2a_reference.py
24491dbe93ac7800d6a6807e4f1a832bbd72e4c945dd175f0dacdcd808e181a6  Tests/FWH/reference/analytic.jsonl
4a2a92fe0ac8721195bf5e5ddbd945ef37c94ca25dc0d108c90e80d78dabf8d7  Tests/FWH/reference/dual_rotor.json
87c5dd4d01f35c774b15a7352aababb7bff148e06749bac734fbd66226ba8173  Tests/FWH/sample/fwh.h5
455534327e01d37230308e17413d1aff4f9e9f74eb4c57d84d4401d572be87c7  Tests/FWH/sample/fwh.xdmf
233573ff0bc112595af063a3e60e001ca1968789de38a09e74a6a8fcf16b7776  Source/SurfaceSampling.md
49ce15496aed0cdcaf36e6879ddbb3b6be73844499efee1868f4196dc717457a  Docs/fwh-task.md
b40d7ec786d0b844869ab45755125621edcc00d8f9ac26b30b2ed23164db99f3  Tools/plan_regression.py
8e9e36882f9776f961cf4a1cd8ddd1ce848b31c2bae110a74489972997772687  Tests/Reviews/test_plan_regression.py
```
