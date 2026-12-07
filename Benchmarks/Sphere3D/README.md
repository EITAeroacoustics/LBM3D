# Sphere3D 开发案例

`SphereCase.H` 与 `PreprocessCase.cpp` 提供球体初始宏观场和几何参数；静态 Surfel 与反射目标计划由前处理程序在 V13/V14 稀疏加密包中生成。分层球体的运行、位级检查和物理验收见 [RefinedSphere3D](../RefinedSphere3D/README.md)。

`T24_open_boundary.py` 单独验证 V8 单层均匀流的 x-low 速度入口、x-high 固定密度出口与 y/z 周期边界。它检查 0／1／2／10 步、1／2／3／4 rank 的整场一致性和奇步边界截面。该测试不包含 Surfel。历史单层球体 Surfel 测试与数据已随旧路线移除。
