# ExaFlow 历史资料

当前用法见[运行手册](../../Examples/README.md)，版本见[基线](../../BASELINE.md)，支持范围见[验证清单](../LBM-support.md)。这里按原始任务和版本追溯决策。历史命令只适用于对应源码、输入与制品。复验仍须遵守[现行资源限制](../LBM-project-constraints.md#测试范围与资源限制)。

[历史审查索引](../../Tests/Reviews/README.md)按八个主题汇总各轮候选、结论与限制。审查原件、失败记录、图表和数据保留在原目录。历史验收登记表按仓库根目录解释证据路径。

## 退役测试的追溯

原件可用 `git show 82456b61:仓库相对路径` 查阅。历史 CLI、数据和摘要只对应同版源码。当前调度见[分级选测](../../Tools/regression_selection.md#按验收等级调度)。

| 原路径 | 现行处理 |
|---|---|
| `Benchmarks/TGV3D/T00_case_suite.py` | 串行包装不含独立数值判据。[四个原任务](../../Benchmarks/TGV3D/TESTS.md#常规门槛)按命中项直接执行，保留命令、退出码和各自结果 |
| `Benchmarks/RefinedSphere3D/l0_probe_headers/{D144,D192}.Header` | 旧版探测头超出现行规模。保留 D96 正例和拒绝旧格式的负例，历史记录见[布局说明](../../Benchmarks/RefinedSphere3D/README.md) |
| `Tests/PackageConsumer/preprocess_cpu_package_20261206.json` | 旧 V4 安装记录。当前安装验收继续使用同版双端 SDK、消费测试和 MPI 兼容检查 |
| `Tests/FWH/p5/check_candidate.py` | 本轮基线中的副本与封存清单不匹配。历史核验使用 `exaflow-fwh-p5-20261218` 中的原脚本和清单。现行交付、联合面及续算检查保留 |
| `Benchmarks/SurfaceVisibility/{generate,profile_vs,bitmap_vs,summary_vs}.py` | VS3 固定源码摘要已不适用现行实现。使用[对应提交与复现说明](../../Benchmarks/SurfaceVisibility/README.md)查阅研究原件 |

## 手册版本

| 版本 | 手册与源稿 | 适用边界 |
|---|---|---|
| 当前 | [配置与运行](../../Examples/README.md) · [输入参数](../../Examples/InputNames.md) · [图文手册](../Manual/README.md) | 实际作业按安装包的配置手册核对。旋转数据回放不能作为运动壁面计算的依据 |
| 2026-12-17 | [用户手册](../20261217/user.pdf) · [TeX](../20261217/user.tex) | P1 文档使用 `plane.output` 和 `surface.output`。按该版配置复现 |
| 2026-12-15 | [冻结文档集 R2](../20261215/README.md) · [用户手册](../20261215/user.pdf) · [TeX](../20261215/user.tex) | 核心标签 `exaflow-core-baseline-20261215`。旧键为 `plane.output_file` 和 `surface.density_file`，同目录另有核心与理论手册 |

## 计划与决策

| 阶段 | 原件 | 查阅要点 |
|---|---|---|
| AMReX 接入前 | [复用评估](AMReX/AMReX复用评估.md) | 26.11 接口调查。当前网格管理职责见[架构约束](../LBM-project-constraints.md#架构与版本边界) |
| AMReX 网格统一 | [G0～G6 实施计划](AMReX/AMReX网格管理实施计划.md) · [后续复核](../../Tests/Reviews/amrex_grid_five_passes_20261213.md) | 保留 16³ 四层 TGV 的物理判据失败记录。结构或位级通过不能替代物理验收 |
| 空间搜索与通信 | [审计及基线](../spatial-query-audit.md) · [实测与限制](../spatial-query-results.md) | 统计源码位置与实际运行成本分开。保留 BoxArray 查询复用、IBM 缓存、支撑稀疏交换及 DenseBins 默认配置的对照 |
| 模型预研 | [VLES 技术方案](Research/VLES技术调研与实施规划.md) | 研究暂停，模型可用范围以支持清单为准 |
| 旧版分支计划 | [阶段总计划](DevelopmentPlans/next-phase.md) · [验收细则](DevelopmentPlans/phase-acceptance.md) · [登记表](DevelopmentPlans/phase-acceptance.csv) | 2026-12-15 的阶段编号仅用于原任务。现行编号见[风洞路线](../../项目目标.md#工业-cae-产品路线) |
| 算例配置迁移 | [原计划](../../Examples/CaseMigrationPlan.md) | 保留原路径供验收记录引用。现行模板按[安装组件](../../Examples/README.md#选择模板)区分 |

## 采样与声学

[安装与恢复](../FWH-install.md) · [离线声学手册](../FWH.html) · [生产采样协议](../../Source/SurfaceSampling.md)

| 记录 | 适用范围 |
|---|---|
| [原任务书](../fwh-task.md) · [交接说明](../fwh-handoff.md) · [验收台账](../fwh-acceptance.csv) · [交接表](../fwh-handoff.csv) | 交接中的 [Matrix 清单](https://github.com/EITAeroacoustics/LBM3D/blob/lbm3d-fwh-tests-20261217/Tests/FWH/Matrix_candidate.sha256)和[旧读取器](https://github.com/EITAeroacoustics/LBM3D/blob/lbm3d-fwh-tests-20261217/Tools/read_fwh.py)随 2026-12-17 测试标签查阅。原任务文档保留在候选清单和选测工具引用的路径 |
| [分阶段验证](../../Tests/FWH/README.md) · [V1 协议](../../Tests/FWH/v1/PROTOCOL.md) | P2-E～G 旧并行写入试验的校验脚本和 MPI 夹具见 [P3 源码快照](https://github.com/EITAeroacoustics/LBM3D/tree/exaflow-fwh-p3-20261218/Tests/FWH)。独立工具包中的相对路径从对应解包目录起算 |
| [P4 记录](../FWH-P4.md) · [P5 独立验证](../FWH-P5-independent.md) · [P5 定版审查](../FWH-P5-release-review.md) | [P5 候选清单](../../Tests/FWH/P5_candidate.sha256)须对照 `exaflow-fwh-p5-20261218` 核验。运动数据回放不代表生产求解器支持旋转域 |
| [P6 定版审查](../FWH-P6-release-review.md) | [旧打包脚本](https://github.com/EITAeroacoustics/LBM3D/blob/exaflow-fwh-p6-20261218/Tools/package_fwh_p6.py)与[旧清单](https://github.com/EITAeroacoustics/LBM3D/blob/exaflow-fwh-p6-20261218/Tests/FWH/P6_release.sha256)属于 P6 标签。当前使用[打包工具](../../Tools/package_fwh.py)、[交付清单](../../Tests/FWH/exaflow-fwh.sha256)和[交付检查](../../Tests/FWH/check_p6_delivery.py) |

## 基准与研究

| 专题 | 从哪里查起 | 结论边界 |
|---|---|---|
| 固定 EB2 曲壁 | [生产复验](../../Benchmarks/CurvedWMLES/merge_check.md) · [J 专项](../../Benchmarks/CurvedWMLES/j_acceptance.md) · [旧算法与数据](../../Benchmarks/CurvedWMLES/README.md#历史对照) | 原位保留候选重构、反射与压力试验。参照[球体长时程](../../Benchmarks/CurvedWMLES/long75/README.md)及[复验条件](../../Benchmarks/CurvedWMLES/long75/REPRODUCE.md)判断网格敏感性 |
| 固定球体 | [版本与协议](../../Benchmarks/RefinedSphere3D/README.md) · [矩形布局研究](../../Benchmarks/RefinedSphere3D/RECTANGULAR_GRID.md) | 原协议由 T40、T49、T53 按摘要引用。保留原件、判据与失败记录。现行球体测试不超过 D96 |
| 表面密度 | [顶点旧记录](../../Tests/Reviews/hf14_20261213.md) · [质心迁移](../../Tests/IBM/centroid_20261216.md) · [现行 T67](../../Tests/IBM/T67_surfel_centroid_density.py) | [原 T67](https://github.com/EITAeroacoustics/LBM3D/blob/exaflow-core-baseline-20261215/Tests/IBM/T67_surfel_vertex_density.py) 验证顶点数据。当前脚本验证面元质心，不能互换 |
| 周期与分层 | [TGV 算例](../../Benchmarks/TGV3D/README.md) · [验证命令](../../Benchmarks/TGV3D/TESTS.md) · [两层涡](../../Examples/RefinedTGV/README.md) · [四层球体](../../Examples/RefinedSphere3D/README.md) | 区分开发夹具、安装模板和物理验证 |
| 旋转与滑移 | [旋转球 A02](../../Benchmarks/RotatingSphere/README.md) · [滑移离线参考](../../Benchmarks/SlidingInterface/README.md) · [区域设计](../../Source/RegionAssembly.md#研究设计与适用边界) | 推导、旧脚本和夹具保留在原研究上下文，生产范围仍为静态网格 |
| 可见性搜索 | [VS3／VS4 离线研究](../../Benchmarks/SurfaceVisibility/README.md) | 生成器依赖特定源码摘要。匹配版本及复现步骤见原目录 |
