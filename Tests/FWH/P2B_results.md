# P2-B 双桨文件对实读记录

2026-12-17，候选 `7805de27 + 772d3d45c79236e1fcac86be9742e513d0259870eb2c13cdca9cd27e0f6572df`。本地工作站 a-Default-string，Linux，Python 3.10.12，NumPy 1.26.4，h5py 3.12.1，HDF5 1.14.4，ParaView 5.10.0-RC1。单进程顺序验证，计算线程限制为 1，GPU 可见列表为空。设置 PV 指向目标 pvpython 或其环境脚本，执行 `python3 -B Tests/FWH/check_p2b.py --pvpython "$PV"`。同步复跑 P2-A 通过。

## 存储决议

冻结[唯一 V1 路径表](../../Source/SurfaceSampling.md#4-存储与续算)。交付 [XDMF](sample/fwh.xdmf) 41,276 B 和 [HDF5](sample/fwh.h5) 82,800 B。每面仅一份零相位几何，四面硬链接到三份运动。按全局时间行号逐帧分组，直接定位三个动态数组。两份文件一起移动，入口为 XDMF。

- 初试 HyperSlab 从 [T,N] 和 [T,N,3] 取帧，Xdmf3ReaderT 列出时间及七个数组名，实际取得的网格只含四个静态数组。补充切片类型和精度后仍出现 `Skipping unrecognized array type [None]`，两轮各 60 次。该结论限本机目标版本，未保留两套布局。
- 两读取器把 XML UInt/8 显示为 unsigned int。HDF5 保持 U64，XML 改为 Int/8，实读整数宽度为 8 字节。临时副本以 9007199254741009 检查整数读取，两端均原值返回。正式样例仍按面内 0 起连续编号。
- 当前 48 个动态数据集净值 3,840 B。四面一万帧将产生 120,000 个动态数据集。P2-F 需另计元数据、索引、打开及发布耗时。本轮未测生产并行吞吐。

## 实际读取

复制交付样例、重新生成并移动新文件对，分别从另一个工作目录访问。先检查 XML 和 HDF5 类型、路径、时间轴、运动硬链接及数值。随后每份文件对分别启动 Xdmf3ReaderT 和 XDMFReader，更新管线并取回实际 VTK 网格。前者按块名定位再提取，后者按网格选项单选。每个时刻都先全选再逐面单选。无显示环境出现 X 授权提示，未渲染。空命令返回 0 但不输出核对记录的反例已被拒绝。

下表记录实读面内编号 0 的密度，四轮结果一致。列名括号内为每个数组的元组数。前两面是四边形，后两面是三角形，均按 Mixed 多边形流读取。

| 帧 | 步 | 时刻 | envelope (6) | wall (6) | front_blades (4) | rear_blades (8) |
|---|---|---|---|---|---|---|
| 4 | 8 | 2.0 | 1.0006437301635742 | 1.0012397766113281 | 1.001835823059082 | 1.002431869506836 |
| 1 | 2 | 0.5 | 1.000607967376709 | 1.001204013824463 | 1.0018000602722168 | 1.0023961067199707 |
| 3 | 6 | 1.5 | 1.0006318092346191 | 1.001227855682373 | 1.001823902130127 | 1.0024199485778809 |
| 2 | 4 | 1.0 | 1.000619888305664 | 1.001215934753418 | 1.0018119812011719 | 1.0024080276489258 |
| 4 | 8 | 2.0 | 1.0006437301635742 | 1.0012397766113281 | 1.001835823059082 | 1.002431869506836 |

每轮有 24 × 4 个独立样本，末次回访第 4 帧。共 80 次逐面全选与单选配对检查。所有面元的 density、velocity 三分量和 pressure_fluctuation 与解析表逐值相等。surfel_id、顶点和有序连接完全一致。参考 centroid、normal 和 area 的最大分量误差 |实测−参考| / max(1, |参考|) 为 1.4402893292434462e-16，限值 1e-12。参考构型无漂移。实际转动还原、独立 CPU 读取器及 MPI 续写分别由后续阶段验收。

临时搬迁目录自动删除，已清除六套探索副本和空工作目录。以下为候选输入 SHA-256 清单，候选摘要按代码块内容含末尾换行计算。P2-A 历史记录仍对应当时的候选。

```text
693f4c054031072c0b432135d835548161bf6280d1a7dea47430c8a21c4c7801  Tests/FWH/check_p2a.py
ba34787fd7595ba36f415a9738167da647ced7a487c15ecb57671cecf8dd2b8a  Tests/FWH/check_p2b.py
84e1dc8f6a5bd385fc37bb21462bd5193f466c74f2a600a9fbe0724562806ac5  Tests/FWH/p2a_fixture.py
bb2c5edbfed2e6b48824a4ec3232d2c83b2f93c26c03899c555177351aadf6d3  Tests/FWH/p2a_reference.py
ceb9835e123a1329967c52310a2d82d1956b64a656c0d5bc612ed0e7482de0cb  Tests/FWH/read_p2b_paraview.py
cc013e59ec1179992533a8fdec5d8da4201d9faab88827c610cf4ffdf2015ee7  Tests/FWH/write_p2b.py
24491dbe93ac7800d6a6807e4f1a832bbd72e4c945dd175f0dacdcd808e181a6  Tests/FWH/reference/analytic.jsonl
4a2a92fe0ac8721195bf5e5ddbd945ef37c94ca25dc0d108c90e80d78dabf8d7  Tests/FWH/reference/dual_rotor.json
87c5dd4d01f35c774b15a7352aababb7bff148e06749bac734fbd66226ba8173  Tests/FWH/sample/fwh.h5
455534327e01d37230308e17413d1aff4f9e9f74eb4c57d84d4401d572be87c7  Tests/FWH/sample/fwh.xdmf
bef6350b692a86e238f6121f42688bb175f7d46c52b0c998484388e09cacb50c  Source/SurfaceSampling.md
2e0aa278c9fc27bd03d0f39de6c1d6cd968ca4f5f39824b0a87a78987ca78a3f  Docs/fwh-task.md
836aff1e83d76066da0eceeab19ad7c6b258835c0489483e38cd990e268090b4  Tools/plan_regression.py
3a390b10ba7167489f2e9b44fbd405fe902e2e36c99102694e5bd11e79c57733  Tests/Reviews/test_plan_regression.py
```
