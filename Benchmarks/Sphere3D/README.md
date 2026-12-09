# Sphere3D 开发案例

`SphereCase.H` 与 `PreprocessCase.cpp` 提供球体初始宏观场和几何参数；静态 Surfel 与反射目标计划由前处理程序在 V13/V14 稀疏加密包中生成。分层球体的运行、位级检查和物理验收见 [RefinedSphere3D](../RefinedSphere3D/README.md)。

`T24_open_boundary.py` 单独验证 V8 单层均匀流的 x-low 速度入口、x-high 固定密度出口与 y/z 周期边界。它检查 0／1／2／10 步、1／2／3／4 rank 的整场一致性和奇步边界截面。该测试不包含 Surfel。历史单层球体 Surfel 测试与数据已随旧路线移除。

`T24_open_boundary.py` 同时覆盖 V9 的 y/z 开放远场均匀流，包含 x 与侧面交线的 AA 奇偶步、1／2／3／4 rank 短程整场一致性，以及低黏度单卡 200 步检查。另用 `96×24×24`、`u_x=0.1`、`ν=0.0048` 的混合边界均匀流运行 12000 步，检查 1／4 rank 整场逐位一致、密度、动能和最小分布函数。`sphere.side_far_field=1` 配合 `geometry.is_periodic=0 0 0` 为分层小球生成 V15 包；侧面物理反射率及升阻力敏感性仍待验收。

[本轮 V9 GPU 均匀流记录](v9_side_far_field_lowvisc_gpu_20261209.json)保存 0／1／2／10 步、1／2／3／4 rank 的整场哈希，以及低黏度 200 步检查。

`T62_sparse_sponge.py` 使用均匀流对照 V9 与 x-min、y-min 两个贴边缓冲区的 V17 稀疏包，检查默认最大强度 0.5、仅存储受影响格点、首步缓冲区内有效且区外逐字节不变，0／1／2／10 步的 1／2／4 卡整场逐字节一致，以及 1／2／4 rank 前处理写包结果一致。它是数值结构门槛，不代表球体反射率或载荷验收。

[V17 单层 GPU 检查记录](v17_face_sponge_gpu_20261209.json)包含 16 组运行；两面与六面配置分别保存 5,120 和 7,552 个 L0 受影响格点。

[V16 单层 GPU 历史检查记录](v16_sparse_sponge_gpu_20261209.json)保存旧矩形区与全局封顶规则的二进制哈希与逐步整场哈希。
