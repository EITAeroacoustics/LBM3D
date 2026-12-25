# 历史审查记录

按问题查找原始候选、对照、失败记录与复验结果。表内日期均为 2026 年，短提交号通常是比较起点。实际受测版本还取决于各记录中的工作树差异和制品摘要。同名阶段编号只在各自专项内有效。

[现行支持范围](../../Docs/LBM-support.md) · [版本与对照起点](../../BASELINE.md) · [历史手册与研究资料](../../Docs/Archive/README.md)

[核心](#核心求解与架构) · [网格](#amrex-与网格) · [几何](#前处理与几何) · [并行](#多卡与性能) · [壁面](#les-与壁面模型) · [输出](#科学数据与恢复) · [声学](#采样与声学) · [交付](#软件质量与交付)

## 核心求解与架构

| 日期或基线 | 原始记录 | 复核范围与限制 |
|---|---|---|
| 12-12～14 | [AA 寄存器](aa_gpu_20261213.md) · [逐面边界](face_boundaries_20261212.md) · [边界矩阵](boundary_matrix_20261213.md) · [AA 映射](aa_mapping_20261214/README.md) | 碰撞与存储相位见[格点碰撞对照](../Core/cell_collision_20261212.md)，与三类边界的回归分开判断 |
| 12-13～14 | [集成](chen_integration_20261214.md) · [Chen 2006](chen_release_20261214.md) · [运行计划](run_plan_20261214.md) | 固定层级同步及资源统计，定版结论限单机 |
| 12-15 | [架构](baseline_architecture_20261215.md) · [命名](architecture_naming_20261215.md) · [斜向入口](architecture_oblique_20261215.md) · [案例注册](case_registration_20261215.md) | 查接口、装配和入口条件变更 |
| 12-15 | [P0/P1](core_p01_20261215.md) · [P2](core_p2_20261215.md) · [P3](core_p3_20261215.md) · [P4](core_p4_20261215.md) · [P5](core_p5_20261215.md) · [P6](core_p6_20261215.md) | 静态核心从输入与布局保护到断点身份、模块边界与安装接口 |
| 12-15～17 | [P7](core_p7_20261215.md) · [P8](core_p8_20261215.md) · [核心标签](exaflow_core_20261215/README.md) · [后续定版](core_rc_20261217.md) | P7 限单机，保留脚本待加强项。12-17 另有 512 档独占补测 |
| `6218d2f6` | [K1～K5](core_k15_6218d2f6.md) · [寄存器](core_k1_registers_6218d2f6.md) · [规则大块](core_k1_regular_box_6218d2f6.md) · [128³](core_k1_128_6218d2f6.md) · [256³ 与 512³](core_k1_scale_6218d2f6.md) | 按制品和块尺寸核对 K1，单块与多块分别比较 |
| `6218d2f6` | [整体布局](core_aa_layout_6218d2f6.md) · [访存](core_memory_6218d2f6.md) · [面带筛查](core_local_band_6218d2f6.md) · [奇步直访](core_local_direct_6218d2f6.md) · [路由质量](ibm_direct_mass_6218d2f6.md) | 区分实施前筛查、实测和生产采纳 |
| `9aa02384` | [快速复核](architecture_9aa02384.md) · [合入前复核](architecture_T2_9aa02384.md) | 用后者核对集成范围 |
| `e12d5804` | [执行边界](architecture_a06_e12d5804.md) · [字段输出](architecture_fields_e12d5804.md) · [切面释放](architecture_release_e12d5804.md) · [体场搬运](architecture_volume_e12d5804.md) · [初始化](architecture_init_e12d5804.md) | 前五轮围绕采样、发布和工作区生命周期 |
| `e12d5804` | [网格编号](architecture_topology_e12d5804.md) · [原生支撑](architecture_support_e12d5804.md) · [紧凑表](architecture_compact_e12d5804.md) · [索引](architecture_indices_e12d5804.md) · [驻留](architecture_residency_e12d5804.md) | 后五轮追踪拓扑复用、索引与内存 |
| `e12d5804` | [十轮综合](architecture_merge_e12d5804.md) · [集成复验](architecture_t2_e12d5804.md) · [V24 迁移](case_v24_e12d5804.md) | 综合审查有条件进入回归，受影响 T2 随后通过。V23 证据与 V24 迁移分开 |

## AMReX 与网格

| 日期或基线 | 原始记录 | 复核范围与限制 |
|---|---|---|
| 12-13 | [架构冻结](amrex_architecture_release_20261213.md) · [并行读写与断点](amrex_ax01_06_restart_20261213.md) · [G0～G6](amrex_grid_20261213.md) · [G7～G10](amrex_grid_short_20261213.md) | 从网格生成到固定布局读写。层间合并另见 [M4.3](../../Benchmarks/Refinement/m43_20261213.md) |
| 12-13 | [五轮复查](amrex_grid_five_passes_20261213.md) · [定版前](amrex_grid_pre_release_20261213.md) · [固定网格定版](amrex_grid_release_20261213.md) | 原七个生产模板和一个验证模板的检查不覆盖 16³ 四层 TGV 物理失败项 |
| `6218d2f6` | [M0～M3](amrex_m03_6218d2f6.md) · [M4～M6](amrex_m46_6218d2f6.md) · [合入前](amrex_premerge_6218d2f6.md) | 前两份为开发复核。M7 暂缓，集成范围查最后一份 |

## 前处理与几何

| 日期或基线 | 原始记录 | 复核范围与限制 |
|---|---|---|
| 12-11～13 | [STL 输入](stl_input_stabilization_20261211.md) · [凸体](binary_stl_convex_stabilization_20261212.md) · [工作树复审](binary_stl_worktree_review_20261212.md) · [EB2](eb2_geometry_20261212.md) · [区域与粗化](refinement_regions_20261213.md) | 核对几何限制的演变，旧凸体范围不可直接套用到新版本 |
| 12-15 | [奇步重叠](ibm_odd_20261215/README.md) · [反射表初始化](v23_rows_20261215.md) | 固定几何及旧 V23 反射表 |
| `591e7fb9` | [D0～D3](ibm_d03_591e7fb9.md) · [T2 复核](ibm_d03_t2_591e7fb9.md) · [T34 退出](t34_mpi_exit_591e7fb9.md) | 保留 AMReX 非阻塞邻居通信，另核对四卡退出可靠性 |
| `e12d5804` / `4329fc5f` | [反射载荷](ibm_e03_e12d5804.md) · [前处理与并行 I/O](preprocess_io_4329fc5f.md) | 载荷快测和大规模写包各有基线 |

## 多卡与性能

| 日期或基线 | 原始记录 | 复核范围与限制 |
|---|---|---|
| 12-13～15 | [512 退出](exit512_20261213.md) · [T21 与 T16 退出](mpi_exit_20261215/README.md) | 512 单次异常未复现，保留非阻断跟踪结论 |
| `820c903a` | [MPI 六批](MPI_820c903a.md) | 复验跨批依赖，范围限单节点、最多四卡 |
| 12-14 | [AA 扩展](aa_scaling_20261214/README.md) · [Halo 完成](halo_finish_20261214/README.md) · [反射边界](wall_scaling_20261214/README.md) · [T16 启动](t16_portability_20261214.md) | 对照工作量、计时范围及模型。128 档扩展效率仅参考 |
| 12-14～15 | [块归属](mapping_owners_20261214/README.md) · [映射日志](mapping_startup_20261214/README.md) · [M5 阶段](m5_stage_20261214/README.md) · [后续验证](m5_followup_20261214/README.md) · [UCX](t16_ucx_20261215/README.md) | M5 的分区建议和 UCX 的 10+50 窗口均为历史口径，[现行 T16](../../Benchmarks/SquareDuctScaling/README.md)另列 |
| `6218d2f6` | [小块与等待](core_aa_halo_6218d2f6.md) · [本地 Halo](core_local_halo_6218d2f6.md) · [解包调度](core_split_halo_6218d2f6.md) · [通信感知分区](locality_sfc_6218d2f6.md) | 核对执行流依赖、数据归属与吞吐，分区快测不替代集群验证 |

## LES 与壁面模型

| 日期或基线 | 原始记录 | 复核范围与限制 |
|---|---|---|
| 12-13～15 | [A5 局部 LES](a5_20261213.md) · [P8 研究合入](merge_wmles_sliding_20261215.md) | 集成研究不代表生产程序支持滑移或旋转 |
| 12-19 | [M0 范围](les_main_20261219/SCOPE.md) · [M0～M2](les_main_20261219/README.md) · [短程核对](les_main_20261219/checks.md) · [M3 摘录](les_main_20261219/M3-results.md) · [M3 回归](les_main_20261219/M3.md) | 平壁统计和 TGV 谱限原工况，不能外推到曲壁 |
| 12-19 | [M4 性能与发布](les_main_20261219/m4/README.md) · [M5 合并前](les_main_20261219/M5.md) | 单机候选结论。曲壁另见[独立证据](../../Benchmarks/CurvedWMLES/README.md) |

## 科学数据与恢复

| 日期或基线 | 原始记录 | 复核范围与限制 |
|---|---|---|
| 12-13 | [生产路径](hdf5_production_20261213.md) · [V2](hdf5_v2_20261213.md) · [驱动选择](hdf5_auto_20261213.md) · [HF24 退役](hf24_20261213.md) · [续算复测](release_rc_hdf5_20261213.md) · [定版审查](release_hf24_20261213.md) | HF24 记录定版阻断。旧后端与自动选择仅供追溯，当前按 [Subfiling 约定](../../Source/README.md#subfiling-归档) |
| 12-13 | [XDMF](xdmf_20261213.md) · [顶点与体场](hf12_20261213.md) · [时序](hf14_20261213.md) | 历史顶点密度与[面元质心密度](../IBM/centroid_20261216.md)语义不同，序列不可拼接 |
| 12-14～17 | [诊断](diagnostics_20261214.md) · [P0/P1](scientific_fields_20261217.md) · [P1.1～P1.4](field_plan_20261217.md) | 诊断和场输出分开验证。按各自版本核对字段与时序 |
| `f1529176` | [C0～C3](c03_f1529176.md) · [收益](c03_summary_f1529176.md) · [T2 审查](c03_T2_f1529176.md) | 快速性能对照与集成验证分开查阅 |
| `f1529176` | [工作区](c2b_f1529176.md) · [异步](c2c_f1529176.md) · [同步](c2d_f1529176.md) · [单槽](c2e_f1529176.md) · [恢复授权](c2f_f1529176.md) · [提前回写](c2g_f1529176.md) · [T2 收口](c2g_T2_f1529176.md) | 不同持久化试验是备选方案，第七轮受影响的集成回归限定通过 |
| 版本迁移 | [Subfiling](subfiling_t2.md) · [旧接口退役](legacy_retirement_e12d5804.md) · [退役后复核](paraview_t2_e12d5804.md) | 区分独立后端、旧版接口退役和读回验证 |

## 采样与声学

| 日期或基线 | 原始记录 | 复核范围与限制 |
|---|---|---|
| 12-11～12 | [探针分组](probe_groups_stabilization_20261211.md) · [接口复审](user_config_20261212.md) | [同日运行包验证](../Core/user_config_20261212.md)另有交付范围 |
| `f1529176` | [可穿透面通信](c3_f1529176.md) · [静态采样](c3b_f1529176.md) · [行调度](c3c_f1529176.md) | 按 A/B 制品核对传输、回放及性能 |
| 12-19～21 | [P0 风洞](tunnel_p0_20261219/README.md) · [五轮维护](quality_20261219.md) · [短窗复审](quality_ab9003bd.md) · [V24 复验](v24_4329fc5f/README.md) | 固定单体启动窗只验证流程。独立声学工具另见[分阶段交付记录](../../Docs/Archive/README.md#采样与声学) |

## 软件质量与交付

| 日期或基线 | 原始记录 | 复核范围与限制 |
|---|---|---|
| 12-11～13 | [集成审查](full_tree_audit_20261211.md) · [代码定版](code_release_20261212_AC2vx7.md) · [补充复审](release_recheck_20261213.md) · [免编译交付](unified_delivery_20261213.md) | 按原环境和模板清单理解覆盖范围 |
| 12-14～15 | [统一基线](unified_release_20261214.md) · [定版复审](unified_final_20261214.md) · [按需回归](targeted_regression_20261215.md) | 保留 T16 对模型、启动器与设备证据的核对 |
| 12-15 | [V23 候选](v23_package_20261215.md) · [待验证项](v23_release_20261215.md) · [安装组件](v23_verification_20261215.md) · [联合复审](v23_joint_20261215.md) | 安装组件专项通过，联合候选仍记录定版阻断 |
| 编译与测试效率 | [CUDA 依赖](cuda_incremental_6218d2f6.md) · [BE 初审](BE_4329fc5f.md) · [BE-01～03](BE_b07245c6.md) · [BE-04～07](BE_54028422.md) | 核对构建复用、回归选择及阻断项。执行规则见 [BE](../../Docs/BE-review.md) |
| 按提交定位 | [重构前查错](PreRefactor_8be2f116.md) · [四十批](quality_b5bc54dd.md) · [迭代复验](iterative_4329fc5f.md) · [优化集成](mature_4329fc5f.md) · [CAE 迭代](CAE_77da651c.md) | 依次以 `8be2f116`、`b5bc54dd`、`4329fc5f`、`4329fc5f`、`77da651c` 为起点。按各自候选核对未结项 |
