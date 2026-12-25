# P2-E 分区重排与断点续写验收

2026-12-17，本地工作站 a-Default-string，Linux，GCC 11.4、Open MPI 4.1.2、Parallel HDF5 1.14.6、Python 3.10.12、NumPy 1.26.4、h5py 3.12.1。候选 `7805de27 + 805fa4080308f15c9649daa913b8d92a671591ba11d1b381bf7d9a1d7fd42dca`。单节点，CPU MPI 最多四进程，计算线程限一，GPU 可见列表为空。

在仓库根目录以 `python3 -B Tests/FWH/check_p2e.py --hdf5 /path/to/parallel-hdf5` 运行，替换为安装前缀。详见[原版本复现说明](https://github.com/EITAeroacoustics/LBM3D/blob/ab79e06006b18ca42023a32e54947c177d5f4aee/Tests/FWH/README.md#p2-e-cpu-mpi-分区与人工断点续写)。最终候选独立编译、连续运行两轮，每轮 8 个 MPI 作业。测试专用驱动只构造小型属性、段首索引和运动硬链接，复用 P2-B 的 XDMF 发布。几何、时间步、物理时刻、授权历史和新场值由 Parallel HDF5 MPIO 分布式读写。写入期间无整面汇聚。归档关闭后由单进程按帧独立核验。

## 所有权与唯一写入

规范面序为 envelope、wall、front_blades、rear_blades，面内编号从 0 起，对应拼接行 [0,6)、[6,12)、[12,16)、[16,24)。全局行 i 的人工采样者为 (i+1) 对活跃进程数取余，按写入目标分组并倒序打包。首次交换行号，接收端检查范围、数量和重复项，每帧按固定路由交换五分量 FP64。写入端按连续行区间复位。下表按进程号列出两轮核验一致的分工。

| 进程数 | 采样行数 | 写入区间 | 每帧发往其他进程的行数 | 每进程静态几何 B |
|---|---|---|---|---|
| 1 | 24 | [0,24) | 0 | 3264 |
| 2 | 12 / 12 | [0,12)、[12,24) | 6 / 6 | 1632 / 1632 |
| 4 | 8 / 8 / 8 / 0 | [0,8)、[8,16)、[16,24)、空 | 6 / 5 / 5 / 0 | 960 / 1104 / 1200 / 0 |

四进程中的进程 3 无几何和采样行，仍参与 MPI 交换和全部集体读写。无本地数据时内存和文件空间同时选择空集。四进程每帧有 16 行跨进程重排，净字段通信 640 B。静态几何按各数组首维切片，和采样行分别统计。

## R05 人工断点

- 连续 1、2、4 进程及两种常规续写均只出现步 2、4、6、8，对应时刻 0.5、1、1.5、2。每份完整归档 96 个样本，五分量、稳定编号、拓扑、几何、运动参数与还原运动数组同 P2-B 连续参考逐位一致。续写段首索引独立检查，整份 HDF5 的字节布局允许不同。
- 第 3 步将未满两帧的第一批提交为 1 行。四进程复制步 2，再追加步 4、6、8。段首 [0,1]，累计提交行数依次为 1、3、4。
- 第 5 步记录提交数 2，父作业继续写完四帧。旧步 6、8 的每个面元 x 速度加 1，先验证 48 个旧尾段样本确实有差异。新前缀仅复制步 2、4，追加正常步 6、8，段首 [0,2]。另将父段步 2 的后桨面元 0 的 z 速度加 0.25，重新绑定该试验副本后标记保留，旧尾段仍被排除。
- 断点计数来自批次刷新后回读的提交属性。测试驱动在父作业关闭后用文件对 SHA-256 绑定人工记录。第 5 步授权数为 4、授权数为 1、父摘要不符均在创建输出前拒绝。每份父文件对在子作业前后摘要相同。下列每行依次为轮次、子作业、父 XDMF 与父 HDF5 的 SHA-256。

```text
1 resume3 dacb6b10df3ce94f09d152fcc259809c90dc0ca3fd7179bcbe9141852635c3b9 e061df90bc9132022316452c0febb05191f797d50ff4cc4e5a9ee800217e2d0a
1 resume5 455534327e01d37230308e17413d1aff4f9e9f74eb4c57d84d4401d572be87c7 7cda9cdf84e4d6354146004a97b3fa9139696dce7ea500dc9e22a6fdce924b35
2 resume3 dacb6b10df3ce94f09d152fcc259809c90dc0ca3fd7179bcbe9141852635c3b9 bf4be108f7903f748c53dfc2268f0697b7b6aae1ade82c32ad6e5b07fd489fd2
2 resume5 455534327e01d37230308e17413d1aff4f9e9f74eb4c57d84d4401d572be87c7 ea8fb07c28b5b06b0f1642c400a629be83c675330d15aacf377c9651b9bfe0ab
```

## 复制与追加

批长 2。单位为净字段字节和各阶段进程最大耗时（ms）。静态数组每作业另计 3264 B。每复制或追加一帧另有 16 B 时间轴。复制历史包含时间轴和前缀提交，追加包含路由、写入及批次提交。空前缀无历史复制。表中不含启动、预建描述、最终完成标志、关闭、XML 发布和独立回读。每个输出目录恰有两个文件。

| 轮次 | 作业 | 授权行 | 追加后累计行 | 复制 B | 追加 B | 几何 ms | 历史 ms | 追加 ms |
|---|---|---:|---|---:|---:|---:|---:|---:|
| 1 | continuous1 | 0 | 2, 4 | 0 | 3840 | 4.36 | 0.00 | 37.03 |
| 1 | continuous2 | 0 | 2, 4 | 0 | 3840 | 7.07 | 0.00 | 44.56 |
| 1 | continuous4 | 0 | 2, 4 | 0 | 3840 | 6.44 | 0.00 | 34.61 |
| 1 | parent3 | 0 | 1 | 0 | 960 | 7.07 | 0.00 | 17.09 |
| 1 | resume3 | 1 | 3, 4 | 960 | 2880 | 8.81 | 19.98 | 37.08 |
| 1 | parent5 | 0 | 2, 4 | 0 | 3840 | 7.29 | 0.00 | 36.35 |
| 1 | resume5 | 2 | 4 | 1920 | 1920 | 6.36 | 21.70 | 18.41 |
| 1 | resume_marker | 2 | 4 | 1920 | 1920 | 7.19 | 25.27 | 23.70 |
| 2 | continuous1 | 0 | 2, 4 | 0 | 3840 | 13.02 | 0.00 | 36.26 |
| 2 | continuous2 | 0 | 2, 4 | 0 | 3840 | 7.04 | 0.00 | 36.44 |
| 2 | continuous4 | 0 | 2, 4 | 0 | 3840 | 8.03 | 0.00 | 54.93 |
| 2 | parent3 | 0 | 1 | 0 | 960 | 4.96 | 0.00 | 16.17 |
| 2 | resume3 | 1 | 3, 4 | 960 | 2880 | 9.06 | 19.36 | 34.70 |
| 2 | parent5 | 0 | 2, 4 | 0 | 3840 | 5.17 | 0.00 | 34.21 |
| 2 | resume5 | 2 | 4 | 1920 | 1920 | 7.24 | 29.86 | 17.53 |
| 2 | resume_marker | 2 | 4 | 1920 | 1920 | 7.81 | 22.79 | 21.32 |

## 调试与限制

初试由串行端预建延迟分配的时间轴，两进程在首次扩展后报告下一字段数据偏移 30925 和 24533，出现属性写入失败、对象头损坏或刷新阻塞。最终由所有进程共同创建时间轴，按两行分块，扩展时提前分配，单进程写入时刻值，其余进程空选。两轮均检查实际分配属性与全部数据。试验同时修正了预期发送量计算，三个活跃进程不能按相同取整结果估计各自保留行数。

P2-A 至 D 复跑、179 项单元测试、风格与模块边界检查通过。临时文件对、模拟断点和测试二进制用后删除。人工分区和本机文件系统只验证数据语义。资源与元数据开销留给 P2-F，真实求解器断点留给 P3，本轮不评价 GPU 或多节点并行效率。

## 候选清单

以下文本含末尾换行，按 UTF-8 计算摘要。结果和台账不参与。

```text
e19310995cdf8c3987936fa025306f7de0a0b3cb1dc48cd23f517e3e88cf7550  Postprocess/FWH/motion.py
ff71050edf1c9e0bb42b256ba53c84d43317d57e516e7e1e9b8cce2f515d8804  Postprocess/FWH/replay.py
693f4c054031072c0b432135d835548161bf6280d1a7dea47430c8a21c4c7801  Tests/FWH/check_p2a.py
ba34787fd7595ba36f415a9738167da647ced7a487c15ecb57671cecf8dd2b8a  Tests/FWH/check_p2b.py
f15cb766f0f0ecb6aa0c1a74db61ab1adf4e21890f2b17d48ed0d903015a2142  Tests/FWH/check_p2c.py
9e6e179581325deecbff9bcefc67043e2ff0d432b88694684fcedc6d5c86ec65  Tests/FWH/check_p2d.py
3fd12e5288aa0ca9d958e40bc523980fa2c7293a6ce17edd58b8b18c0ce362dd  Tests/FWH/check_p2e.py
84e1dc8f6a5bd385fc37bb21462bd5193f466c74f2a600a9fbe0724562806ac5  Tests/FWH/p2a_fixture.py
bb2c5edbfed2e6b48824a4ec3232d2c83b2f93c26c03899c555177351aadf6d3  Tests/FWH/p2a_reference.py
ceb9835e123a1329967c52310a2d82d1956b64a656c0d5bc612ed0e7482de0cb  Tests/FWH/read_p2b_paraview.py
cc013e59ec1179992533a8fdec5d8da4201d9faab88827c610cf4ffdf2015ee7  Tests/FWH/write_p2b.py
4860e238e8c0cf9427889cf2d821bd4e17838bc786846c25caf1f202d27095da  Tests/FWH/p2e_mpi.cpp
24491dbe93ac7800d6a6807e4f1a832bbd72e4c945dd175f0dacdcd808e181a6  Tests/FWH/reference/analytic.jsonl
4a2a92fe0ac8721195bf5e5ddbd945ef37c94ca25dc0d108c90e80d78dabf8d7  Tests/FWH/reference/dual_rotor.json
87c5dd4d01f35c774b15a7352aababb7bff148e06749bac734fbd66226ba8173  Tests/FWH/sample/fwh.h5
455534327e01d37230308e17413d1aff4f9e9f74eb4c57d84d4401d572be87c7  Tests/FWH/sample/fwh.xdmf
db1598f60ba4b865c40d41ad0078c25344ddd8e363b7c098ce0af7305f5c8e96  Source/SurfaceSampling.md
dfdd75fd6295985107a32b322c2126992624025f25e14b11d7fd1f1e8acb695e  Docs/fwh-task.md
439f92284d03cbd1875a7fa218a8a86c01b5190ba2ef2cae850b8adb0b934b0b  Tools/plan_regression.py
a2567563191aec179f1903ce043b40a443221d0eea6bfae6bcdc6800439450df  Tests/Reviews/test_plan_regression.py
```
