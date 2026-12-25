# ExaFlow 版本基线

## 版本与兼容性

| 标识 | 含义 | 使用方式 |
|---|---|---|
| `exaflow-wmles-lbm-static-v1.0.0` · `3f0ac75e` | 首个静态网格 WMLES-LBM 求解器源码标签 | 复现首版时按标签检出。日常开发记录实际提交和本地差异 |
| `LBM3D 0.1.0` | 首版 [CMake 工程版本](CMakeLists.txt) | 构建与安装包可能显示这个版本。仅凭它无法确定 Git 提交 |
| V24 | CPU 前处理生成的案例包格式 | 前处理与求解器配套使用。旧格式须按[迁移步骤](Examples/README.md#升级旧算例包)重新生成 |
| HDF5 V2 | 求解器精确断点格式 | 保留原包及全部分片，核对模型身份和恢复条件。改变壁面律或采样高度后从包初态重算 |

首版包含[固定曲壁 Spalding 和 PGE-WM](Benchmarks/CurvedWMLES/merge_check.md)，默认分区为 AMReX `weighted_sfc`。复现原分区选择时显式设置 `run.mapping = automatic` 并省略 `run.mapping_weights`。比较性能时还要核对实际块归属、卡数和计时窗口。版本标签记录源码，验证范围按[支持清单](Docs/LBM-support.md)逐项查阅。

## 如何确定比较起点

在源码工作树中记录 `git rev-parse HEAD` 和 `git status --short`。复核相对首版的改动时可运行以下命令。若评估另一批改动，请换成相应起点。

```sh
git diff --stat exaflow-wmles-lbm-static-v1.0.0
python3 -B Tools/plan_regression.py --base exaflow-wmles-lbm-static-v1.0.0 --explain
```

选择器只生成计划。涉及 LES 或壁面函数时应保留模型相关检查。实测与复用范围按[回归说明](Tools/regression_selection.md)记录。

## 从输入到结果

```text
preprocess.inputs + 可选二进制 STL
        │
        ▼
CPU MPI/OpenMP ── AMReX AmrMesh、EB2 ──► V24 分布式案例包
                                              │
run.inputs + 可选 HDF5 V2 断点 ──► 运行计划、分区、状态恢复
                                              │
                         SingleLevelDriver 或 FixedHierarchyDriver
                                              │
                 每层 AA 推进、同层 Halo、边界与最细层 IBM
                       固定层级按 Chen 2006 同步粗细界面
                                              │
                     只读采样、诊断、载荷、科学场、精确断点
```

| 责任 | 代码位置 | 保持稳定的约定 |
|---|---|---|
| 配置与装配 | [Input](Source/Input)、[Application](Source/Application) | 解析、预检、建立运行计划、绑定适配器。模型和输出选项在入口处理 |
| 网格与前处理 | [Preprocess](Source/Preprocess)、[Case](Source/Case) | AMReX 负责网格生成、层级、分块、集合与分区。项目决定物理区域、加密和固体内粗化策略、负载代价、EB2 到 D3Q19 的输运映射 |
| 数据交换 | [CaseIO](Source/CaseIO)、[断点](Source/Application/Checkpoint.cpp) | 包记录布局与物理约定。求解时按实际 rank 重分区。大数组按所有权并行读写，完整标记最后发布 |
| 时间推进 | [Solver](Source/Solver) | 单层与固定分层驱动控制步号、停止和进度。每个父步两个子步，按同步时刻观察复合场 |
| 方法与通信 | [LBM3D](Source/LBM3D)、[Refinement](Source/Refinement) | 每层一份 AA 状态和一层 ghost。Halo 保留 Begin/Finish 与主机暂存。固定 2:1 粗细界面使用 Chen 2006 体积拆分与合并 |
| 模型与固体 | [IBM](Source/IBM)、[松弛策略](Source/LBM3D/RelaxationPolicy.H)、[平壁与曲壁接口](Source/PhysicsModelInterfaces.md#现行接口) | 几何和输运修正由独立模块持有。碰撞使用有效松弛时间，采样、单位换算与写回留在调用路径 |
| 观测与输出 | [Sampling](Source/Sampling)、[Output](Source/Output) | 步末按需读取物理状态。外部观察者不得自行解释 AA 槽或改写推进状态 |

## 计算与输出范围

- **计算核心**　三维 CUDA/MPI，目标 Ma < 0.3。D3Q19、三阶平衡态、BGK、原地 AA。FP64 运算，默认 FP32 存储相对静止平衡态的偏差。诊断由物理方向读取器解码。支持均匀体积力，正强度海绵格点排除 Guo 源项和半步冲量。
- **区域和边界**　支持单层、固定局部加密、固体内部自动粗化及 L0 稀疏吸收层。六面分别配置，周期面必须配对。支持静止无滑移、完全滑移、镜面对称、含切向速度的入口、密度出口和远场。具体组合受案例与层级约束，开放边界不能与体积力组合。
- **静止几何**　凸体与非凸体经同一 EB2 路径重建。支持[独立双 STL](Examples/Assembly/README.md)和具名静止固体、逐体及合计载荷。联合几何的扩展支撑盒须分离，运动、接触和近距离重叠支撑未开放。
- **并行存储与结果**　使用 Parallel HDF5。案例包、科学场、FW-H 和断点只使用 Subfiling，见[归档约定](Source/README.md#subfiling-归档)。支持跨分区恢复、分组探针、截面、体场、表面密度与 XDMF 时间序列。可视化表面密度不具备完整 FW-H 数据契约。
- **开发接口**　SDK 分离 kernel 与 solver，提供只读步末观察者和单步修正接口。[MultiRegionDriver](Source/Solver/MultiRegionDriver.H) 可协调独立单层域的共同步号。各域独立推进，调用方持有状态，所有 rank 须提供一致的区域定义。实际支持的模型组合见[支持清单](Docs/LBM-support.md)。

## 历史基线

- `exaflow-core-baseline-20261215` 记录核心架构重构阶段，详见[定版记录](Tests/Reviews/exaflow_core_20261215/README.md)。当时的开发分支、待办和启动命令保留在[旧版基线说明](https://github.com/EITAeroacoustics/LBM3D/blob/3f0ac75e30fe9f9b68e0156c3ddb87523ac257de/BASELINE.md)。
- `exaflow-les-baseline-20261219` 用于追溯 [LES 和平壁通道](Tests/Reviews/les_main_20261219/M3.md)的限定验收。固定曲壁接入后的证据另见[曲壁复验](Benchmarks/CurvedWMLES/merge_check.md)。
- 旋转域和滑移界面保留为[历史设计](Source/LESAndSlidingInterface.md)。当前工程范围和多节点验证计划见[实施任务](LBM3D实施任务.md)。
