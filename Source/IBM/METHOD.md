# 固定 Surfel 反射输运

本项目只保留固定凸体的反射目标输运路线。前处理在稀疏 2:1 层级的最细层生成 Surfel、流体格体积和质心、按源格与 D3Q19 方向归并的输运片段及目标行。V13/V15/V17 共用此求解端路线；V15 增加 y/z 开放远场，V17 增加六面 L0 稀疏缓冲。求解器的 `ReflectedTransportCorrection` 按本次网格块映射建立源格采样和 AA 目标槽路由。Surfel 支撑必须留在最细层有效区，不跨粗细界面，也不执行动态重网格。

## 几何与分布函数

以源格局部坐标表示碰撞后物理分布函数：

```text
φ_xq(r) = f*_xq + b_xq · (r − μ_x)
```

`μ_x` 为源格流体质心，`b_xq` 由体积加权邻格重构。静态反射计划把源格按目标格切成子体积 `R`，保存体积 `V_R` 和一阶矩 `M_R`；每条路线贡献为 `V_R f*_xq + b_xq · (M_R − V_R μ_x)`。同一源格及方向的直达与反射体积和应等于源流体体积；同一目标格及物理方向的入射体积和应等于目标流体体积。两个闭合账本由前处理和包读取检查。

`f*` 由 `PhysicalPopulationReader::ReadPostCollisionCell` 在 IBM 源格重算 BGK／Guo 碰撞值；该接口没有海绵强度场，因而不加入 Type II 吸收项。当前固定层级只在 L0 设置海绵、在最细层执行 Surfel，且案例包要求两者隔开。将来若允许同一格点同时受海绵与 IBM 作用，须先扩展碰撞后采样的数据契约及位级测试。

梯度限制器对同一 `(源格,q)` 的全部路线使用同一个 `0≤θ≤1`，使各路线质量非负；一阶矩偏差的源端和为零，因此限制器不改变该源方向的总质量。若源平均 `f*_q` 已经为负，应报告数值失稳。最终目标物理分布函数由目标槽唯一写入者在 FP64 中稳定归并，再编码成 FP32 静止平衡态偏差。

前处理的几何分辨率容差由 `surfel.clipping_fraction`、`area_fraction`、`grazing_fraction`、`fluid_zero_fraction` 和 `target_partition_fraction` 控制；默认值见 `SurfelTolerances.H`，有效值在日志中输出。FP64 舍入保护与这些可配置容差分开，例如不可分辨扫掠支撑以 `64ε² V_cell` 判别，扫掠重算使用 `4096ε V_support` 的尺度。求解器用固定的 `route_closure_roundoff_ulps=64` 检查源路线体积及每步质量闭合；它只容纳 FP64 求和舍入，不是几何调参项。正流体目标即使极薄也保留真实直达路线。案例包校验静态几何，目标行构建时检查体积闭合并去掉零体积行；每步的源端和隐式前驱分布函数有效性由求解器检查。具体常量和错误界以 `ReflectedTransportFragments.cpp`、`ReflectedTransportMerge.cpp`、`ReflectedTransportValidation.cpp`、`ReflectedTargetRows.cpp`、`ReflectedPopulationGpu.cpp` 与 `ReflectedTargetWriter.cpp` 为准。

复合流体质量诊断允许静态记录的流体体积至多高于单格体积 `1e-12` 的相对量，并将这部分舍入超额视为零缺失体积；界限由 `CompositeFluidVolumeCorrection.cpp` 中的 `max_fluid_volume_excess_fraction` 定义，不改变 IBM 输运。

AA 偶步从本格点正向槽读取，碰撞后写本格点反向槽；奇步从上游邻居反向槽读取，再向邻居正向槽散布。IBM 只通过 `PhysicalPopulationReader` 解码物理方向。偶步 IBM 写回须在 Halo 填充之前完成；奇步须在常规反向散布与 Halo 完成后覆盖有效区目标槽。具体 rank 路由和通信顺序见[并行步序](PARALLEL_SCHEDULE.md)。

## 最终 Surfel 顶点密度输出

应用层可设置 `lbm3d.surfel_density_path=surface.pvtp`，在最后同步时刻输出裁剪后的 Surfel 多边形及每个顶点的流体侧密度 `ρ`，不输出逐面片载荷；现有整体力和力矩诊断保持原有口径。每个面片以 `(triangle_id, surfel_cell)` 标识。当前等温 D3Q19、`dt=dx` 的单位契约给出 `c_s²=1/3`，因此 `p=ρ/3`，相对静止参考态 `ρ₀=1` 的压力扰动为 `p′=(ρ−1)/3`；输出 `ρ` 即可恢复压力，无需独立压力列。

新前处理包按网格块把面片顶点写入 `SurfelFacets/Box_*`；原有 Surfel 反射输运记录不变。运行时仅在请求输出时，从最细层受影响块及其邻块建立临时单分量密度场。先用 `PhysicalPopulationReader` 求完整流体格点的密度，排除包中标记的固体及裁剪格点，再以每个顶点坐标为目标，对附近完整流体格中心密度做加权线性重构。同一几何顶点使用相同的格点模板，不经面片中心值插值；输出的是流体侧重构值，不是固壁上独立存储的物理状态。各 rank 写 `.vtp` 分片，将密度作为顶点 `PointData`，根 rank 写 `.pvtp` 汇总文件，供 ParaView 着色。旧包缺少绘图顶点，申请此输出前须重新前处理。数值门槛见 `Tests/IBM/T67_surfel_vertex_density.py`；近壁密度的网格收敛仍需随球体物理验收分析。

## 验证状态

V13 小球和 D48 包已经通过 0／1／2／10 粗步、1／2／4 rank 的整场 19 分量逐位对照。D48 的后期 Re=250 载荷及近壁检查达到单项门槛，但外层界面改变使横向升力变化超过预设敏感性门槛；D96 的长程物理结果仍需按[球体物理验收协议](../../Benchmarks/RefinedSphere3D/ACCEPTANCE.md)判定。结构、位级一致和静态几何闭合不等于球体物理验收。相关脚本见[RefinedSphere3D](../../Benchmarks/RefinedSphere3D/README.md)。

几何反射思路参考 [Hoefnagel 等预印本](https://arxiv.org/abs/2509.05035)；其结果不能直接代替本项目三维 D3Q19、BGK、AA 和混合精度实现的验证。
