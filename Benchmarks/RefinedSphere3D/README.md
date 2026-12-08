# RefinedSphere3D：V13/V14 球体案例

当前 Surfel 只使用固定凸体的反射目标输运。V13 案例包包含稀疏矩形块 2:1 层级、逐层初始宏观场与流体体积／质心，以及最细层的 Surfel 和反射目标计划。V14 在相同数值路线下分别记录入口、出口缓冲宽度。前处理只生成静态数据；求解器以本次 `DistributionMapping` 分布式读取并执行 AA 推进。

## 测试职责

| 脚本 | 检查内容 |
| --- | --- |
| `T33_sparse_sphere.py` | 生成 V13 包、分布式读写、静态几何与短程运行；可选中心截面 VTK |
| `T34_sparse_sphere_bits.py` | 0／1／2／10 粗步 × 1／2／4 rank 的全部有效区 19 分量逐位一致、质量与载荷账本 |
| `T35_re250_sparse.py` | 读取完成包做指定 Re、步数和载荷窗口的物理试算；可输出真实粗细网格中心截面 |
| `T36_near_wall.py` | 从完成包准备切割格采样点，再分析近壁速度符号与体积加权统计 |
| `T40_re250_fixed_gates.py` | 按冻结的 Re=250 阈值审查长程和敏感性结果 |
| `T42_l5_surface_shell.py`、`T44_compact_support_shell.py` | 准备与审核 D96 六层候选布局 |
| `T58_fluid_routing.py` | 检查静态流体记录跨 rank 路由 |

T33 示例：

```sh
python3 Benchmarks/RefinedSphere3D/T33_sparse_sphere.py \
  /path/to/lbm3d_preprocess /path/to/lbm3d /shared/output/sphere-v13 \
  --ranks 4 --gpu-devices 0,1,2,3 \
  --package-contract /path/to/lbm3d_refinement_package_contract \
  --transport-package-contract /path/to/lbm3d_reflected_transport_distributed_contract
```

T34 使用 T33 输出的 `inputs` 和已完成包。测试目标 `lbm3d_refined_surfel_contract` 需在验证构建中显式编译。T35 的 `trial_complete` 只表示计算完成，物理放行必须按[验收协议](ACCEPTANCE.md)逐项检查。Re=250 优先；通过后再测试 Re=100 和 Re=300。D48 基准的后期载荷与近壁单项检查已有记录，但外层界面敏感性未通过；D96 的载荷、网格、球面、边界敏感性仍待验收。短程逐位一致不能代替这些物理门槛。

分层接口采用守恒体积拆分／合并，Surfel 只在最细有效区生效。相邻层固定 2:1，每个子区距父层边缘至少两父格；物理补丁宽度和界面位置须按案例收敛确定。x 向速度入口／固定密度出口与 y/z 周期组合的缓冲只施加于 L0。详细数值关系见[IBM 方法](../../Source/IBM/METHOD.md)和[并行步序](../../Source/IBM/PARALLEL_SCHEDULE.md)。

保留的 V13/V14 JSON 文件是相应输入和构建下的测试证据，不自动证明后续源码版本的物理精度。已被修复版本替代的早期试算，以及未采纳或已回退的候选记录，不再放在当前测试目录；这些记录可从 Git 历史追溯。当前失败的界面敏感性证据仍保留，不能将其视为物理验收通过。
