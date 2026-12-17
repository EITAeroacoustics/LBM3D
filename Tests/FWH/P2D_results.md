# P2-D 刚体运动与速度系还原验收

2026-12-17，在本地工作站 a-Default-string 以 Linux、Python 3.10.12、NumPy 1.26.4、h5py 3.12.1、HDF5 1.14.4 执行。候选 `7805de27 + 8fe1d07b5db9001fedc8ce69ee4745dadfdd98b1b8961c467fcb6d1528d7dd64`。单进程，OpenMP、OpenBLAS 各限一线程，未使用 GPU。

从仓库根目录执行 `python3 -B Tests/FWH/check_p2d.py`。检查经[独立回放入口](../../Postprocess/FWH/replay.py)读取实际文件对，再用[运动模块](../../Postprocess/FWH/motion.py)还原。参考端独立使用绕 +x 轴的三角分量公式。解析向量逐分量比较，误差为绝对差除以 max(1, 参考绝对值)，限值 1e-12。归档场值与写入输入逐位核对。

## 结论

9 组共 880 个面元时刻。最大归一化误差 1.4988010832439613e-15，出现在前桨区附加桨毂的第 2 步、面元 3 的 y 向壁速。静止区所有指标误差为零。四面四帧的净场值为 3,840 B，增加同区桨毂后为 4,480 B。

- R01、R02 在第 4 步直接核对顶点 2。初始点分别为 (2,4,4) 和 (6,4,4)，两区域角速度为 π/2 和 −π，初相为 0 和 π/2。实际点分别为 (2,3,5)、(6,3,3)，壁速分别为 (0,−π/2,0)、(0,−π,0)。初始 +y 法向分别转至 +z、−z，均在容差内。
- R03 检查轴上点、零转速保留后桨初相、前桨 t=4 与后桨 t=2 整圈闭合。整圈另用回放出的运动参数直接计算，未向四帧文件追加记录。逐帧核对所有顶点对间距、顶点壁速、质心、面积、单位外法向、质心壁速及法向分量。按移动后有序顶点重新计算多边形面积和外法向，避免只检查未变的面积字段。
- 区域及网格声明换序、整体时钟平移 +10 后的运动数组与原样例逐位一致。另将前后桨参考时刻分别置为 9.875 和 10.25，采样仍为 10.5、11、11.5、12。姿态随各自时钟改变并与独立解析一致。
- R04 静止惯性流和 U=(0.125,−0.0625,0.03125) 各用两种输入。直接输入的最大流速误差均为 0，旋转系输入在人工写入端执行一次转换，两种工况的最大误差分别为 2.220446049250313e-16 和 2.220446049250313e-16。两条输入路径之间存在浮点舍入差异。回放与对应文件中的速度逐位一致。

## 分区误差定位

表中区域按物理运动区划分。步为绝对粗步，面元、顶点和分量均从 0 起，标量分量记 0。并列取首次出现。

| 区域 | 指标 | 最大误差 | 用例 | 步 | 面 | 面元或顶点 | 分量 |
|---|---|---:|---|---:|---|---|---:|
| fixed | vertex | 0 | sample | 2 | envelope | vertex 0 | 0 |
| fixed | vertex_wall | 0 | sample | 2 | envelope | vertex 0 | 0 |
| fixed | centroid | 0 | sample | 2 | envelope | 0 | 0 |
| fixed | normal | 0 | sample | 2 | envelope | 0 | 0 |
| fixed | wall_velocity | 0 | sample | 2 | envelope | 0 | 0 |
| fixed | normal_velocity | 0 | sample | 2 | envelope | 0 | 0 |
| fixed | absolute_velocity | 0 | sample | 2 | envelope | 0 | 0 |
| fixed | distance | 0 | sample | 2 | envelope | vertices 0/1 | 0 |
| fixed | polygon_area | 0 | sample | 2 | envelope | 0 | 0 |
| fixed | outward | 0 | sample | 2 | envelope | 0 | 0 |
| fixed | unit_normal | 0 | sample | 2 | envelope | 0 | 0 |
| front | vertex | 0 | sample | 2 | front_blades | vertex 0 | 0 |
| front | vertex_wall | 0 | sample | 2 | front_blades | vertex 0 | 0 |
| front | centroid | 3.05047e-16 | hub | 6 | hub | 3 | 1 |
| front | normal | 5.55112e-17 | offset | 4 | front_blades | 3 | 2 |
| front | wall_velocity | 1.4988e-15 | hub | 2 | hub | 3 | 1 |
| front | normal_velocity | 8.46545e-16 | hub | 2 | hub | 3 | 0 |
| front | absolute_velocity | 1.11022e-16 | rest_relative | 8 | front_blades | 0 | 2 |
| front | distance | 3.55271e-16 | offset | 2 | front_blades | vertices 2/3 | 0 |
| front | polygon_area | 1.66533e-16 | offset | 2 | front_blades | 0 | 0 |
| front | outward | 9.99201e-16 | hub | 2 | hub | 1 | 1 |
| front | unit_normal | 2.22045e-16 | hub | 2 | hub | 3 | 0 |
| rear | vertex | 0 | sample | 2 | rear_blades | vertex 0 | 0 |
| rear | vertex_wall | 0 | sample | 2 | rear_blades | vertex 0 | 0 |
| rear | centroid | 2.18821e-16 | offset | 8 | rear_blades | 0 | 2 |
| rear | normal | 2.77556e-17 | offset | 2 | rear_blades | 3 | 1 |
| rear | wall_velocity | 1.48426e-15 | sample | 6 | rear_blades | 0 | 2 |
| rear | normal_velocity | 1.27222e-15 | sample | 2 | rear_blades | 2 | 0 |
| rear | absolute_velocity | 2.22045e-16 | rest_relative | 6 | rear_blades | 0 | 2 |
| rear | distance | 5.55112e-16 | offset | 4 | rear_blades | vertices 6/7 | 0 |
| rear | polygon_area | 1.66533e-16 | offset | 4 | rear_blades | 0 | 0 |
| rear | outward | 5.55112e-16 | offset | 2 | rear_blades | 5 | 1 |
| rear | unit_normal | 1.11022e-16 | offset | 4 | rear_blades | 3 | 0 |

## 复现证据

下列每行列出用例、面元时刻数、净场值字节数及按帧、面名和运动数组原始字节计算的 SHA-256。摘要用于同环境下换序和平移对比，跨平台判断使用上述解析容差。

```text
PASS sample 96 samples 3840 bytes bb631ff02816ef843f5cbab9882add5f32924fc55c4a2b083cddae92912432b7
PASS permuted 96 samples 3840 bytes bb631ff02816ef843f5cbab9882add5f32924fc55c4a2b083cddae92912432b7
PASS shifted 96 samples 3840 bytes bb631ff02816ef843f5cbab9882add5f32924fc55c4a2b083cddae92912432b7
PASS hub 112 samples 4480 bytes 4edaf87fc694003387769e405a63a70777f29824146bafac54b6369c25cffcaa
PASS offset 96 samples 3840 bytes 788ca58c66593b61d2736a5138ce83398b4aa7bd90f7245a898ef1ab475da989
PASS rest_absolute 96 samples 3840 bytes fe177b3646a22ccffc52ee7b5cce3826a29a878a2ba636c0d37fa763af940fb6
PASS rest_relative 96 samples 3840 bytes f98d9ac054863c65280b4b25a7f7291a9b1173212f0471706ecc2a00a9215121
PASS uniform_absolute 96 samples 3840 bytes 6f609eb34136a973f4e319019e6c88b14a6cabaab5d85d2bd97259688dd7953b
PASS uniform_relative 96 samples 3840 bytes ce9110fbc0db995d5419865687f1d931ff826ad557117b38cddc9c731217a54d
```

P2-A、P2-B 两种 ParaView 读取器、P2-C 及 178 项审查单元测试复跑通过。保留冻结样例，每组临时文件用后删除。人工夹具仅验证离线运动学和速度约定。MPI 续写、真实滑移域推进及声学物理验收另行开展。

## 候选输入 SHA-256

清单按 UTF-8 含末尾换行计算摘要，不含结果及验收台账。

```text
e19310995cdf8c3987936fa025306f7de0a0b3cb1dc48cd23f517e3e88cf7550  Postprocess/FWH/motion.py
ff71050edf1c9e0bb42b256ba53c84d43317d57e516e7e1e9b8cce2f515d8804  Postprocess/FWH/replay.py
693f4c054031072c0b432135d835548161bf6280d1a7dea47430c8a21c4c7801  Tests/FWH/check_p2a.py
ba34787fd7595ba36f415a9738167da647ced7a487c15ecb57671cecf8dd2b8a  Tests/FWH/check_p2b.py
f15cb766f0f0ecb6aa0c1a74db61ab1adf4e21890f2b17d48ed0d903015a2142  Tests/FWH/check_p2c.py
9e6e179581325deecbff9bcefc67043e2ff0d432b88694684fcedc6d5c86ec65  Tests/FWH/check_p2d.py
84e1dc8f6a5bd385fc37bb21462bd5193f466c74f2a600a9fbe0724562806ac5  Tests/FWH/p2a_fixture.py
bb2c5edbfed2e6b48824a4ec3232d2c83b2f93c26c03899c555177351aadf6d3  Tests/FWH/p2a_reference.py
ceb9835e123a1329967c52310a2d82d1956b64a656c0d5bc612ed0e7482de0cb  Tests/FWH/read_p2b_paraview.py
cc013e59ec1179992533a8fdec5d8da4201d9faab88827c610cf4ffdf2015ee7  Tests/FWH/write_p2b.py
24491dbe93ac7800d6a6807e4f1a832bbd72e4c945dd175f0dacdcd808e181a6  Tests/FWH/reference/analytic.jsonl
4a2a92fe0ac8721195bf5e5ddbd945ef37c94ca25dc0d108c90e80d78dabf8d7  Tests/FWH/reference/dual_rotor.json
87c5dd4d01f35c774b15a7352aababb7bff148e06749bac734fbd66226ba8173  Tests/FWH/sample/fwh.h5
455534327e01d37230308e17413d1aff4f9e9f74eb4c57d84d4401d572be87c7  Tests/FWH/sample/fwh.xdmf
436c247bf260163a3940d8420a8887ac1acf935e890cfa82dd144d2f30b372ad  Source/SurfaceSampling.md
d3fd4229a795f65fb888da5ebcc6e2d3c40e9a5ac3ae7da4b441c61e5c0a158f  Docs/fwh-task.md
35d21452e45ee51a1513b6a18bad92c160ad04d1b957c7b78ad5bc19984586ac  Tools/plan_regression.py
56afebbf74712e4ba27f44da7b69247d79411f8cb9ff17aad464175b31f6a9b2  Tests/Reviews/test_plan_regression.py
```
