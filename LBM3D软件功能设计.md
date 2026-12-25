# exaflow 软件功能与接口

本页说明各程序如何配合。[项目目标](项目目标.md)定义交付范围，[支持清单](Docs/LBM-support.md)列出已有验证的工况。用户参数以[输入手册](Examples/InputNames.md)为准。

## 从几何到声压

| 环节 | 输入 | 职责与输出 |
|---|---|---|
| [CPU 前处理](Source/Preprocess/README.md) | `preprocess.inputs`，固定实体另需二进制 STL | `exaflow_preprocess` 生成网格、边界、初始密度和速度。固定实体另存 EB2 几何与反射输运计划。 |
| [GPU 求解](Source/README.md) | `run.inputs`、案例包，续算时另读匹配的断点 | `exaflow` 按本次 MPI 分区推进流场，按需记录载荷、探针、科学场、固定积分面与断点。 |
| [CPU 声学回放](Docs/FWH-install.md) | 已完成的固壁或可穿透面归档、测点与回放设置 | 独立 FW-H 工具计算声压时程。仅改变接收点时可复用满足采样要求的归档。 |

## 求解与模型

- **网格与并行。** CPU 使用 MPI/OpenMP，GPU 使用 CUDA/MPI。AMReX 管理层级、分块、进程归属和场存储。LBM3D 定义物理区域、加密策略、负载代价与离散输运。案例包不固定运行时的进程归属。启动时各层默认按 AMReX 加权 SFC 分区，跨卡续算时按新分区重建通信和采样计划。
- **数值核心。** D3Q19、三阶速度平衡态、BGK、原地 AA。每层常驻一份 19 分量分布和一层幽灵格，默认以 FP32 存储偏差 `g_q = f_q − w_q`，以 FP64 计算。诊断通过物理方向读取分布，避免把奇偶步存储顺序当成物理方向。
- **固定分层。** 相邻层加密比为 2∶1，每个父步推进两个子步，粗细界面按方向守恒传递。固定实体在最细层执行 EB2 反射。开放面吸收层只作用于 L0。配置组合见[边界与网格限制](Examples/InputNames.md)。
- **物理模型。** 默认 `laminar` 和 `resolved`。启用正系数 Smagorinsky LES 后，单层平壁通道可选 `spalding`，固定加密 EB2 单体可选 [`eb_wmles`](Benchmarks/CurvedWMLES/wall_io.md)。两种曲壁律共用入射收集和 J 高阶矩再入射。具体限制见[模型和载荷](Examples/InputNames.md#模型和载荷)。

## 采样、归档与恢复

| 数据 | 使用约定 |
|---|---|
| 案例包 | 本工作树使用 V24。前处理写完并发布完整标记后，求解器才可读取。改变几何、网格或边界需重新前处理。 |
| [分组探针](Examples/README.md#六面边界和分组探针) | 每组独立指定点表、字段、文件和粗步采样间隔。默认按格心三线性插值，`cell` 读取所在格。跨层数据使用同一粗步时钟，输出 CSV。 |
| [科学场](Source/ScientificOutputDesign.md) | 截面、表面和体场可按终态或时间序列输出。XDMF 用于离线可视化。 |
| [积分面](Source/SurfaceSampling.md) | 固定可穿透面使用三线性插值，固壁面在流体侧重构面元质心值。回放时核对采样间隔、物理尺度、声速和各测点共有的接收时窗。 |
| [曲壁诊断](Benchmarks/CurvedWMLES/wall_io.md#可选输出) | 可按粗步间隔记录最后一个细步的面元状态。总载荷按该粗步内所有细步平均。 |
| [精确断点](Source/README.md#并行-hdf5-断点) | HDF5 V2 保存 AA 状态及各层时钟，恢复时校验案例和模型身份。案例包只有宏观初态，不能替代断点。 |

案例包、科学场、生产积分面归档及断点使用 [Parallel HDF5 Subfiling](Source/README.md#subfiling-归档)。升级时按[迁移说明](Examples/README.md#升级旧算例包)保留原程序、原包和原断点。

## 开发与验证

扩展遵循[模块职责与接口](Source/CoreExtensions.md)。按[关联回归](Tools/regression_selection.md)核对改动范围，分别记录功能、数值一致性、物理精度和性能。旧 F01～F15 编号可在[原设计](https://github.com/EITAeroacoustics/LBM3D/blob/e12d5804588212640553e47e542498b108acaa53/LBM3D软件功能设计.md)中查阅。
