# exaflow 核心开发基线 · 2026-12-15

> 当前 LES 冻结版为 [exaflow-les-baseline-20261219](Release/LES/README.md)，保留 A5 LES 与 W2.2 C 版平壁 Spalding。[维护审查](Tests/Reviews/les_cleanup_20261218/README.md)记录曲面 WMLES 清理及 SDK 迁移。原版 `exaflow-les-baseline-20261218` 可独立回退。

**基线标签 `exaflow-core-baseline-20261215`**　集成分支 `codex/lbm3d-amrex-release` 快进合入 `main`，两者在定版时指向相同提交。本阶段核心架构重构至此结束。后续维护已验收的计算路径，新增能力优先接入现有扩展接口。标签标识分支起点，Chen 2006 冻结标签继续用于追溯数值格式。验收范围见[定版记录](Tests/Reviews/exaflow_core_20261215/README.md)。

## 用户如何运行

产品名为 exaflow，LBM3D 保留为三维格子 Boltzmann 数值核心及 SDK 名称。用户从[输入模板](Examples/README.md)复制案例到可写目录。以下命令使用已安装的程序，无需为案例编译代码。

```sh
exaflow_preprocess --check-config preprocess.inputs
exaflow_preprocess --config preprocess.inputs
exaflow --check-config run.inputs
exaflow --config run.inputs
```

更改几何、网格、加密、初态或边界后重新写包。只改黏度、运行步数或输出设置时可复用有效案例包。精确续算还须满足原断点的模型与状态约束。旧包重新前处理，旧断点用对应程序处理。输入含义、允许的组合和单位见[变量表](Examples/InputNames.md)。

## 从输入到结果

```text
preprocess.inputs + 可选二进制 STL
        │
        ▼
CPU MPI/OpenMP ── AMReX AmrMesh、EB2 ──► V23 分布式案例包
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
| 模型与固体 | [IBM](Source/IBM)、[松弛策略](Source/LBM3D/RelaxationPolicy.H)、[壁面律](Source/LBM3D/WallLaw.H) | 几何和输运修正由独立模块持有。碰撞使用有效松弛时间，采样、单位换算与写回留在调用路径 |
| 观测与输出 | [Sampling](Source/Sampling)、[Output](Source/Output) | 步末按需读取物理状态。外部观察者不得自行解释 AA 槽或改写推进状态 |

## 目前可以使用的能力

- **计算核心**　三维 CUDA/MPI，目标 Ma < 0.3。D3Q19、三阶平衡态、BGK、原地 AA。FP64 运算，默认 FP32 存储相对静止平衡态的偏差。诊断由物理方向读取器解码。支持均匀体积力，正强度海绵格点排除 Guo 源项和半步冲量。
- **区域和边界**　支持单层、固定局部加密、固体内部自动粗化及 L0 稀疏吸收层。六面分别配置，周期面必须配对。支持静止无滑移、完全滑移、镜面对称、含切向速度的入口、密度出口和远场。具体组合受案例与层级约束，开放边界不能与体积力组合。
- **静止几何**　凸体与非凸体经同一 EB2 路径重建。支持[独立双 STL](Examples/Assembly/README.md)和具名静止固体、逐体及合计载荷。联合几何的扩展支撑盒须分离，运动、接触和近距离重叠支撑未开放。
- **并行存储与结果**　使用 Parallel HDF5。案例包与科学场走 MPIO，断点按环境选择 Subfiling 或 MPIO。支持跨分区恢复、分组探针、截面、体场、表面密度与 XDMF 时间序列。可视化表面密度不具备完整 FW-H 数据契约。
- **开发接口**　SDK 分离 kernel 与 solver，提供只读步末观察者和单步修正接口。[MultiRegionDriver](Source/Solver/MultiRegionDriver.H) 可协调独立单层域的共同步号，分别计算多转子的角度、转向与速度。各域暂时独立推进。调用方持有状态，所有 rank 须提供一致的区域定义。

## 待开发与独立验收

| 路线 | 已有起点 | 下一项交付和验收 |
|---|---|---|
| [LES 与壁面函数](Source/PhysicsModelInterfaces.md) | 已接入 Smagorinsky 和部分 Spalding 路径，松弛与标量壁面律已有独立入口。本基线采用 laminar / resolved | 逐步移出剩余直接绑定的模型参数，按真实模型需求扩展策略。独立核对平壁与 EB2 曲面的采样、反馈、跨卡与续算，再做工程物理验收。当前路线仅考虑 LES |
| [多转子滑移网格](Source/LESAndSlidingInterface.md) | 已有独立周期界面研究与[区域时钟](Source/RegionAssembly.md) | 建立区域包与几何归属，验证静止接口守恒，再接单转子、不同转速与旋向的多转子、旋转壁面和联合断点。先验同步、守恒及跨分区恢复，再进入螺旋桨应用 |
| [FW-H 离线声学](Source/SurfaceSampling.md) | 已有采样、Surfel 几何和并行输出 | 先实现固定可穿透脱体面插值和时序回放，再接静止与旋转固壁。刚性固壁在 Surfel 顶点按固定编号记录宏观量，坐标、法向和面速度由包内几何与运动规律还原。独立后处理计算接收点远场 |
| 集群与工程验证 | 单机四卡核心回归、分区与并行 I/O 验证 | 多节点绑定、非连续分区、持续运行、网络和共享存储另验。跟踪 Open MPI/PMIx 退出时序。球体载荷、近壁流动、开放边界及模型的工程物理结论由项目负责人确认 |

## 从基线开支线

记录实际分支起点。若从本标签分出，使用以下命令生成测试计划。后续新基线须替换比较起点。

```sh
python3 -B Tools/plan_regression.py --base exaflow-core-baseline-20261215 --core-only --explain
python3 -B Tools/plan_regression.py --release --core-only --json
```

第一条用于静态核心支线。涉及模型时去掉核心过滤器，按实际改动补对应专项。第二条仅用于正式定版。计划工具只列任务。执行、验收与证据复用分别遵循[开发规范](AGENTS.md)、[双模式回归](Tools/regression_selection.md)和[定版工作流](Tools/stabilization_workflow.md)。

后续改动优先放在新增模块、应用装配或独立观察者中。若必须修改已验收路径，先记录原接口缺少的能力、受影响调用方及最小回归范围。新增功能的默认关闭路径要保持原数值语义和资源开销，避免为预留功能常驻整场宏观量或新增全局等待。
