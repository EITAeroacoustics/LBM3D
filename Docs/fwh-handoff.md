# FW-H 历史成果交接与移植计划

2026-12-17 · codex/exaflow-fw-h · 7805de27 · 核心对照 77446b8a

**集成更新。** 主线 `77446b8a` 与 P3-R4 的组合、实际 2→4 卡复测、原程序缺项及已获批准的兼容性替代验证见[集成复核表](../Tests/FWH/P3_integration.md)。下文的历史对照仍以原工作树为准。

## 当前文件协议交付

以下为 P2-G 移交时的协议和试验记录。当前固定网格流程以[声学工具安装说明](FWH-install.md)和[支持清单](LBM-support.md)为准。

移交版 `EXAFLOW_FWH_V1-1.0.0` 的[协议路径表](../Tests/FWH/v1/PROTOCOL.md)、[独立使用步骤](../Tests/FWH/v1/README.md)、[样例预期摘要](../Tests/FWH/v1/expected.json)及[验收记录](../Tests/FWH/P2G_results.md)可直接用于核心联调。如需重建旧协议包，请在[历史版本](https://github.com/EITAeroacoustics/LBM3D/blob/ab79e06006b18ca42023a32e54947c177d5f4aee/Tests/FWH/README.md#p2-g-文件协议移交)中使用当时的打包命令。核心集成时复用同一人工输入、双端逐值比较和断点前缀判据。

[P3 接口核对及实测](../Tests/FWH/P3_results.md)已覆盖固定域同步读取。后续[生产接入](../Tests/FWH/P3_production.md)已在本分支验证独立掩码请求、具名盒配置、多面发布及有效前缀恢复。移交核心时须协调公共文件接口和断点可选记录，保留未启用时的既有格式。

## P4 静止固壁候选交接

在 P3 正式版本上按 [R0](../Tests/FWH/P4_R0.md)、[R1](../Tests/FWH/P4_R1.md)、[R2](../Tests/FWH/P4_R2.md)、[R3](../Tests/FWH/P4_R3.md)、[R4](../Tests/FWH/P4_R4.md) 复核。生产程序与隔离验证程序分开。当前尚未标记 P4 正式版本。安装及复测见 [R5](../Tests/FWH/P4_R5.md)，用户操作见[配套说明](FWH-P4.md)。

| 交付项 | 验收入口与边界 |
|---|---|
| 用户输入 | [采样接口](../Source/SurfaceSampling.md#静止固壁与声学开发版)。使用 [固定 STL](../Examples/FixedSTL/run.inputs) 或 [具名装配](../Examples/Assembly/run.inputs) 案例。匿名单体省略 `body`，具名包显式指定。 |
| 采样及归档 | 生产预处理器和求解器。含固壁用 `P4_ROWS_2`，纯盒保持 P3。新旧固壁断点不可混用。 |
| 独立验收 | [回放](../Postprocess/FWH/replay.py)和[修复](../Postprocess/FWH/repair.py)。保留 XDMF 及其相对定位的 HDF5 文件对。修复还需要授权断点。 |
| 数值证据 | [三档原始值](../Tests/FWH/P4_R4.json)及[性能原始值](../Tests/FWH/P4_R3.json)。独立测试副本和临时案例不纳入安装。 |
| 版本边界 | 共享的原生质心参考已按可见支撑更新。保留旧摘要追溯。P5 旋转源与 P6 积分程序不随 P4 一并放行。 |

在固定 STL 示例中，将下面三行附加到运行输入，使用未占用的输出前缀。若改用具名装配，另加 `surface_sampling.wall.body = lower` 以采集下体。

```ini
surface_sampling.wall.type = solid
surface_sampling.output = fwh
surface_sampling.interval_steps = 1
```

## 历史快照恢复

本机从分支工作树根目录访问 ../history-P4，为独立恢复的资料仓库。移机时从 exaflow-archive-20261217-P4 取得 snapshot.bundle。使用空目标目录执行以下命令，已有恢复目录时跳过第一行。

    git clone -b archive-snapshot /path/to/snapshot.bundle ../history-P4
    cd ../history-P4
    git rev-parse HEAD
    git fsck --full
    shasum -a 256 -c Tests/FWH/Matrix_candidate.sha256
    git apply --reverse --check --unidiff-zero Tests/FWH/Integration.patch
    python3 -B -m unittest discover -s Tests/Reviews -p test_fwh_matrix.py

快照 e85ab03799eb454c3cb0c5c2727ab83ddbd08317 包含混合工作区。以 f22f7ae4 和 49bd97b6 的 206 项模块变更及专用 Integration.patch 的 34 项接入点为审查边界。[逐文件对照](fwh-handoff.csv)列出快照摘要及两个目标树的同路径情况，路径差异不能单独判定功能缺失。上次按关键词找到的 26 项仅为线索。旧补丁在快照上可反向检查，在本分支正向检查失败。禁止整包覆盖或直接移植通用运行入口。

本次复核通过 bundle 摘要、对象连通性、矩阵清单全部 576 项和 7 项矩阵单测。清单摘要为 be22d1e8f4b54b517f81e47bce56e91ded7efb6038cf4481a89af9d462e521a3。单测使用本机独立环境 ../.fwh-audit-env/bin/python，Python 3.12、NumPy 2.5.5、h5py 3.16.0。该成绩只覆盖历史测试工具，未运行生产数值链。

## 能力核对与取舍

| 范围 | 历史可复用成果 | 当前缺口与移植决定 |
|---|---|---|
| 公共依赖 | 旧运行和写包接入可追踪依赖 | 分支已有 StepObserver、SamplePointPlan，尚无专用实现。main 已有 MeshFile、MeshLayout 和 SurfelSampler。P2 先用人工夹具，生产接入前单独评审与 main 的接口差异，核实公共写入器能否分批追加和发布面拓扑。缺项提给核心维护者 |
| 文件和时钟 | FwhPlan、FwhSeries、FwhRestart、Tools/read_fwh.py 的排序、批次和恢复测试 | 旧 V1–V3 依赖几何文件、祖先和分卷，存 rho ux uy uz。按[现协议](../Source/SurfaceSampling.md)重写为 EXAFLOW_FWH_V1，明确压力扰动、单位及惯性系速度。双文件自包含，不保留旧读取分支。续算按有效前缀写新文件对 |
| 固定脱体面 | FwhGeometry、FwhTopology、FwhLayout、FwhSampling 及 F1–F5 证据 | 提取几何与支撑、所有权和同步采样逻辑。首版限定同层闭合盒。历史 FwhComposite、FwhFit 的跨层 WLS-8 与 seams 另存对照，扩展需单独评审 |
| 固壁与多转子 | 固定可穿透面不能证明固壁能力 | main 的 SampleSurfaceDensity 提供质心密度。还缺速度、压力、稳定面元身份、多 STL 归属、区域运动绑定和静止或旋转固壁源项。参考几何和各区运动定义仅存一次，每帧存宏观场与时间 |
| 离线处理 | Acoustics/Farassat.cpp、Series.cpp、Resources.cpp、Post.cpp、eitfwh.py 及脉冲、频域参考 | 拆开旧序列读取与计算核。先接新入口上的固定面，再独立验证不可穿透条件、运动发射位置及壁速。不得把旧固定面结果外推到双转子 |

## 实施顺序与回归门槛

以下每一行独立提交和复核。新路径先加入按需选测规则。历史脚本只提取参考和判据，不复用旧程序名、包格式或旧环境参数。

| 阶段 | 最小验证与放行条件 | 历史参考 |
|---|---|---|
| P2-A 至 C | [人工参考](../Tests/FWH/P2A_results.md)独立生成四面四帧。[ParaView 实读](../Tests/FWH/P2B_results.md)已按 4→1→3→2→4 通过，冻结逐面逐帧分组。[P2-C 独立 CPU 回放](../Tests/FWH/P2C_results.md)仅传 XDMF，文件对搬迁、区域和积分面声明换序通过 | reader、axis、check_series |
| P2-D 至 G | [P2-D 人工双桨](../Tests/FWH/P2D_results.md)异速反转的位置、法向、壁速与绝对流速均通过。[P2-E 人工续写](../Tests/FWH/P2E_results.md)已验证 CPU MPI 1/2/4 含空进程，2→4 续写仅有 2/4/6/8 帧，步 5 断点排除不同值的旧尾段。[P2-F](../Tests/FWH/P2F_results.md) 已核验批长 2、4/40 帧、24/96 面元，保留逐进程负载和资源记录。P2-G 已通过双端实读、运动和人工断点独立复验 | check_clock、check_storage、check_restart |
| P3 | 常量与线性重构、面积闭合、跨块与空进程。跨层、固体或吸收区支撑在预检定位。验证单层与固定分层同步时刻，真实 2→4 卡恢复逐位对比连续采样。关闭采样后对照同一候选的推进结果及额外分配 | check_geometry、check_package、check_sampling、check_restart |
| P4 | 单体再双 STL。核心 77446b8a 的 T67 质心密度同刻对照，本分支旧版顶点 T67 不适用，另验解析速度和压力，按物体检查面元归属、常压合力与力矩。与 IBM 载荷分列 | 新增固壁参考 |
| P5 | [独立采样库](FWH-P5-independent.md)复用同步采样与 P5_ROWS_1。 | [C3.1 真实快照](../Tests/FWH/P5_C31.md)和 [C6 核心步末发布](../Tests/FWH/P5_C6.md)分项验证。[F4 复审](../Tests/FWH/P5_F4.md)单列 J1 完整耦合在线缺项。 |
| P6 | P2 后可并行准备解析源。P6-A 时域二阶默认、四阶可选，P6-B 直接频域，P6-C 非零均匀来流。积分观测点仅由必填 CSV 给出。固定面验证迟滞时间、符号、幅相、采样收敛和分块连续性。固壁及转子分别等待 P4、P5。先冻结各参考的有效时窗和误差界再运行 | check_pulse、check_band、check_frequency、check_post_resources |

开发按变更选测，球体最高 D96，关闭无关模型。涉及公共输出才补 T78–T80。正式定版另做完整审查。[验收台账](fwh-acceptance.csv)逐项记录候选、环境、命令、误差、资源和证据，状态以台账为准，人工数据不代替真实求解器验收。工程声学验收另列。
