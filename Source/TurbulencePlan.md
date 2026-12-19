# LBM3D 湍流与壁面模型执行方案

## A5 冻结范围

2026-12-18 起，Smagorinsky LES 体内闭合转入维护。依据 [V2 限定签收](https://github.com/EITAeroacoustics/LBM3D/blob/exaflow-les-baseline-20261219/Benchmarks/ChannelWMLES/w22_20261217/README.md)及 [C 版复核](https://github.com/EITAeroacoustics/LBM3D/blob/exaflow-les-baseline-20261219/Benchmarks/ChannelWMLES/w22_20261217/closure/version.md)。[源码摘要](../Benchmarks/ChannelWMLES/A5_20261218.sha256)取自 C 版，覆盖闭合、参数、调度和碰撞依赖。在仓库根目录运行 `sha256sum -c Benchmarks/ChannelWMLES/A5_20261218.sha256` 可比对这五个文件。共享头文件发生变化时按实际影响复核。

- 保持局部非平衡二阶矩、力修正、有效松弛时间计算及 AA 与 IBM 共用的调度语义。保留默认分子路径、显式 Cs=0 的断点身份、`turbulence.cs` 与 `turbulence.filter_width_ratio` 配置。滤宽默认 Δℓ/hℓ=1。V2 的 Cs=0.10 仅为该组算例的系数。
- 维护限于缺陷修复、数值等价的性能优化和回归。若改变数值结果，单列版本并复核受影响的 V2 证据。64³ 失败、128³ 峰时限制和未验证的正强度海绵组合保留。A6 VLES、WALE 和动态 Smagorinsky 暂缓。
- 平壁 Spalding 仅保留 [W2.2 限定范围](https://github.com/EITAeroacoustics/LBM3D/blob/exaflow-les-baseline-20261219/Benchmarks/ChannelWMLES/w22_20261217/README.md)。[本次冻结](https://github.com/EITAeroacoustics/LBM3D/blob/exaflow-les-baseline-20261219/Release/LES/README.md)排除曲面 WMLES 研究增量。

## 原实施方案（历史记录，曲面选项已退出）

2026-12-13 · A5 体内闭合、A7.1 标量反解与 A7.2 平壁修正已接入，见[通道试验](../Benchmarks/ChannelWMLES/README.md)，物理适用范围仍需验证。当前仅考虑 **A5 Smagorinsky LES 与 A7 平壁及曲面 WMLES**。首个工程目标是 Smagorinsky 加 Spalding。A6 暂缓，保留原研究记录。A5 实现与剩余验证见[记录](../Tests/Reviews/a5_20261213.md)。

## 1. 决策与边界

模型接入时参见 [P4 物理模型接口与迁移方案](PhysicsModelInterfaces.md)。旋转域的速度与力项约定见[LES 与滑移界面设计](LESAndSlidingInterface.md)。两者均为提案，固定域沿用现有模型公式、采样单位与适用条件。

- 沿用 D3Q19、三阶平衡态、BGK、原地 AA、一层 ghost、FP64 运算和 FP32 偏差存储。复用 AMReX 的 Geometry、BoxArray、DistributionMapping、ParallelFor、设备容器和锁页缓冲。维持主机暂存及 Halo Begin/Finish 顺序。无新增湍流输运方程、全场速度或常驻涡黏度场。
- 体内闭合与壁面剪切分开选择。下表前三项已接入，spalding 限单层 x/z 周期的 y 平壁通道，正系数与海绵组合受限。首版只支持静止光滑壁面。周期、对称、开放面不施加壁面律。无合格壁面却指定壁面律时明确报错。后续模式未实现前不得静默降级。
- 模型系数、通道网格和误差目标是首轮试验建议。正式物理判据在试算前确认并记录，调参和验收使用不同算例或网格。分辨率不足的无模型算例不能标为 DNS。

| turbulence.model | wall.model | 生效阶段 | 参数与行为 |
| --- | --- | --- | --- |
| laminar | resolved | A5，缺省 | 两项缺省时保持现有计算与输入。禁止多余系数 |
| smagorinsky | resolved | A5 | 显式给出有限、非负的 turbulence.cs。首轮 0.10，零值走原分子路径 |
| smagorinsky | spalding | A7 | 正 Cs，静止双平壁。wall.sample_layer 从 1 起，不超过半通道 |
| smagorinsky | eb_spalding | A7.3，实验 | 正 Cs，固定分层 STL 的 V23 采样包，禁用 wall.sample_layer |
| vles | 暂不开放 | A6 暂缓 | 先验证独立体内闭合，再复用已验收的壁面接口。禁止误用 turbulence.cs |
| laminar | spalding | 暂不支持 | 阻止误将壁面建模结果归为直接解析 |

## 2. 实施前可直接运行的检查

从项目根目录运行，无需 AMReX、GPU 或第三方 Python 包。

```sh
python3 -B -m unittest -v Tests.Reviews.test_turbulence_reference
python3 -B Tests/Reviews/test_turbulence_reference.py > /tmp/lbm3d-turbulence-reference.json
```

[参考测试](../Tests/Reviews/test_turbulence_reference.py)已纳入现有 Tests/Reviews 自动发现范围。JSON 只含 19 个方向、14 组单格输入与期望宏观量和 5 组壁面标量。按 [D3Q19.H](Model/D3Q19.H) 的物理 q 顺序输出，未编码 AA 和 FP32。制造解给定剪切率，正向构造分布，反向用原始二阶矩重新计算 τ。壁面用指数级数生成样本，再用二分求逆。另测六个面上的动量差额与尺度函数极限。上述检查只验证代数和数据约定。

实施第一步先在测试目标中读取相同样本并与设备端结果对照。测试夹具可由 Python 写至临时目录，避免给求解器引入 JSON 依赖。FP64 直接输入与存储路径分开测试，后者用相同解码后的分布构造参考。保留原有跨 rank 逐位门槛。

## 3. A5 体内 LES

### A5.0 冻结基线和输入

1. 保存待改工作区的源码清单、校验和、AMReX 安装路径、编译器、FP32 与测试钩子开关、GPU 映射、MPI 选项及包哈希。工作区有未提交改动，单独记录 HEAD 不足以复现。工作站用校验和核对，生产与验证分别干净构建。
2. 先用原版跑 T08、双缓冲 1000 步、T14、T34 和 T16。记录已有失败及适用版本，保留历史 16³ 四层密度未达标的结论。冻结 P1 文件保持原样。
3. [UserInput.cpp](Input/UserInput.cpp) 的 Reader::Solve 在 T16 分支提前返回。模型读取放到两条路径共同入口。[SolverInput.cpp](Application/SolverInput.cpp) 统一校验用户文本与开发入口。模型选择传给每层构造，驱动器不解析模型。输入摘要打印最终生效的参数和壁面模式。
4. [Checkpoint.cpp](Application/Checkpoint.cpp) 的元数据目前含黏度、层步长及静态包标识。加入非默认模型及全部生效参数、壁面采样规则和算法版本，缺省分子模式保持旧元数据。T75/T77 增加跨 rank 续算和参数冲突拒绝。若壁面引入时间滤波，历史量也要续存，首版采用瞬时采样。

### A5.1 单格闭合

约定 `dt=dx=h`、格子声速平方为 1/3、各层正六面体格子的默认滤宽 Δ=(h³)^(1/3)=h，即 `turbulence.filter_width_ratio = 1`。以下公式采用默认值。显式指定其他比例时将公式中的 Cs 替换为 Cs·Δ/h，仍在本格闭合。输入 ν 为无量纲物理运动黏度。[LBM3D.cpp](LBM3D/LBM3D.cpp) 已给出 τ₀ 和每步力密度冲量 I。Cs 是 Smagorinsky 系数，与声速区分。

```text
τ₀ = 1/2 + 3ν/h                 I = h F
ρu = Σ f_q c_q + I/2
Π = Σ (f_q − f_eq,q(ρ,u)) c_q ⊗ c_q + (u ⊗ I + I ⊗ u)/2
Q = sqrt(2 [Πxx² + Πyy² + Πzz² + 2(Πxy² + Πxz² + Πyz²)])
τeff = (τ₀ + sqrt(τ₀² + 18 Cs² Q/ρ))/2
νt,physical = h (τeff − τ₀)/3
```

这是全对称矩范数的首版候选。由格子应变率模长 `3Q/(2ρτeff)` 和 `τeff−τ₀=3 Cs² |S_lattice|` 得出正根。不要再乘一次物理格距平方。力修正用未乘 Guo 碰撞前因子的二阶矩，I 已含时间步。用有力均匀加速和有力剪切验证符号与时间层，不能仅凭制造解确认离散动力学。[lbmpy 局部闭合](https://cs10.gp.rrze.fau.de/pycodegen/lbmpy/notebooks/06_tutorial_modifying_method_smagorinsky.html)和[力项对应力的影响](https://doi.org/10.1103/PhysRevE.86.016705)提供推导参考。

- 正强度海绵的矩含吸收源，现有 [EquilibriumSponge.H](LBM3D/EquilibriumSponge.H) 排除 Guo。首轮独立评估正强度区维持分子 τ 的方案，零强度区正常 LES。正强度区边界的耗散跳变和反射须单测。未通过前拒绝该组合，禁止默默切换。
- 无力、零应变、正负剪切、三轴旋转、非单位密度、Cs=0、两级 h 为设备测试项。检查有限性与正性。直接 FP64 制造解建议绝对误差 ≤1e−12，零系数路径逐位一致。加入不带修正项的负对照和不同力方向。稀疏界面上仅分子 τ₀−1/2 满足层间倍增，不对 τeff 强加同一比例。

### A5.2 接入并回归

- [AdvanceAA.cpp](LBM3D/AdvanceAA.cpp) 和 [PhysicalPopulations.H](LBM3D/PhysicalPopulations.H) 已共用主机端模型分派。将同一层的模型参数和有效冲量传入两处，复用 [CellCollision](LBM3D/Collision.H) 的半步修正和逐方向写回。碰撞和 [GuoSource](LBM3D/Forcing.H) 使用同一个 τeff。调用前选定模板，分子路径不计算二阶矩。
- 追踪 [PostCollisionCellSampler](IBM/PostCollisionCellSampler.cpp) 到 [ReflectedPopulationGather](IBM/ReflectedPopulationGather.cpp) 的标量 τ 参数。IBM 只向核心请求碰撞后的物理分布，不自行解读 AA 或复算闭合。覆盖奇偶步、远程采样和无本地源 rank。现有碰撞后读取器不能读取正强度海绵源。
- 首先单层周期，再体积力与平壁，再固定层级，最后验证 IBM。停在首个失配的方向、层、rank、AA 相位和格点。回归矩阵见第 6 节。

## 4. A7 壁面建模 LES

### A7.1 先实现 Spalding 标量反解

用 EB2 边界质心或平壁投影点到采样点的正法向距离 y，取壁面相对速度切向模 U。输入为分子 ν、ρ、U、y。首轮固定 κ=0.4、B=5.5。令 x=κu⁺，用下式求解。

```text
Y(u⁺) = u⁺ + exp(−κB) [expm1(x) − x − x²/2 − x³/6]
u⁺ Y(u⁺) = U y/ν
uτ = U/u⁺                       |τw| = ρ uτ²
```

U=0 直接返回零。拒绝非正 y、ν、ρ 和非有限输入。正根在 (0, sqrt(U y/ν)]，Re_y ≤100 时以黏性上界起步，更大时以 2.5 ln(0.55 Re_y) 和上界的较小值起步。上界最多取 1800，此处指数已超出 FP64 有限范围。小 x 用四次起始级数。Newton 越界或导数异常时二分。正根位于 u 和 u Re_y/F(u) 之间，利用该区间宽度与相对残差双判据，失败报告位置和输入，不用上一步值掩盖。首轮与二分基准比对摩擦速度相对误差 ≤1e−10。另测切向反转、静止和任意法向。参考 [OpenLB 壁面模型](https://openlb.gitlab.io/release/content/06_initial_boundary.html)。

### A7.2 平壁闭合

已接入 [ChannelWall](LBM3D/ChannelWall.cpp)。首个几何为 x/z 周期、y 两壁静止的直通道。仅对单面无棱角的流体格启用。用旧态物理速度并包含正确半步体积力。先比较位于第一、第二、第三流体层中心的采样，记录实际 y⁺。不得增加全域 ghost。

对单位格子面，先计算原反射给流体的切向冲量。目标为 `−ρ uτ² t A dt`，t 为相对切向速度单位向量。把目标减原值转换到格子单位并除以格体积，得切向动量密度差 b。对每对入射到流体的切向对角方向分别加减对应 b 分量的一半，轴向不变。六面代数测试已检查零质量增量、零法向动量增量与切向差额。另验正性、方向约定、力矩、AA 两相位、反向流、切向速度为零但原剪切非零。负分布或不相容约束直接报告，禁止单独截断。参考 [Han 等 WFB](https://arxiv.org/abs/2009.04352)。此构造仅适用完整平面 D3Q19 支撑。

### A7.3 再接 EB2 Surfel

[曲面响应验证](../Benchmarks/ChannelWMLES/CURVED_RESPONSE.md)记录可选案例包、GPU 旧态采样和独立受限回写验证。[多次反射预计算](../Benchmarks/ChannelWMLES/WALL_OPERATOR.md)已接入分布式前处理，[曲面反馈](../Benchmarks/ChannelWMLES/WALL_FEEDBACK.md)按真实碰撞后入射矩计算响应并受限写回。缺省壁面保持 resolved。

[曲面反馈 v2 审查](../Benchmarks/ChannelWMLES/WALL_REVIEW.md)已补齐非单位密度静水、镜像支撑、无效采样拒绝及非零限幅统计。GPU 采用预分段的方向沉积，响应组只在根面片处计数。后续区分采样时刻的修正损失、每个子步的触发频率和实际剪切误差，再开展网格、采样距离和长程载荷研究。

[曲面组通信](../Benchmarks/ChannelWMLES/WALL_MPI.md)用 V23 根和接触索引构造当前分区的静态计划。反射与力偶限幅共用同一计划，按实际参与数选择直连或归并回传。对共享组和中心的限幅系数采用精确单位元省略，不改变正性判据和 AA 写入者。

[入射矩和响应通信](../Benchmarks/ChannelWMLES/WALL_MOMENTS.md)复用前处理的沉积矩和响应列，分区确定后一次生成共享重构与成员投影计划。已按实际四卡映射独立核对逐 rank 发送量，跨节点收益和大规模初始化代价待验证。

[逐片支撑试验](../Benchmarks/ChannelWMLES/FACETS.md)已发现独立面片约束的反例。2026-12-14 已用[逐次接触 CPU 回放](../Benchmarks/ChannelWMLES/FACETS.md#2026-12-14-逐次反射与角动量)验证制造输入的角动量增量补偿。[多次反射预计算](../Benchmarks/ChannelWMLES/FACETS.md#多次反射预计算)已在 CPU 回放中按实际接触依赖分组。固定几何时复用入射归并权重、方向响应与小组逆矩阵，每步更新入射分布和目标剪切冲量。生产版拒绝把该平壁模型用于 Surfel。

1. [可见采样计划](../Benchmarks/ChannelWMLES/SAMPLING.md)已在 CPU 前处理测试中沿 EB2 流体法向预计算采样距离、可见源格与插值权重。测试凹角已用逐轴扩展补齐支撑，串行 CPU 已联通旧态采样、碰撞后反射和逐步写回。[格内重构和反射矩](../Benchmarks/ChannelWMLES/GRADIENT.md)已在 CPU 回放核对出发矩、奇数次反射载荷和目标写回。[紧凑正性约束](../Benchmarks/ChannelWMLES/POSITIVITY.md)已在 CPU 回放中预计算出发包围盒、有序反射组和力偶传递界，运行时按当前分布求限幅系数。[分布式正性计划](../Benchmarks/ChannelWMLES/WALL_GUARD.md)已覆盖生产编码回放、跨分区读写和 GPU 出发值保护。非零剪切的分组和力偶约束已接入求解器，长程物理验收待完成。候选点必须在同一流体连通域、最细有效区内，无穿壁或跨层插值。优先局部插值并记录实际 y。若没有有效支撑，报告面片与加密建议。包内不保存 rank，加载后依实际映射去重。只传需要的采样宏观量，记录空 rank、字节和等待时间。
2. [现有反射矩](IBM/METHOD.md)按完全反向推导，偶数次反射净冲量为零。引入切向修正后重新核对每次接触的面积归属、力臂、贡献顺序和非负约束。先做单次斜壁，再做非凸多次接触。若现有记录不足，先明确新增接触信息与包版本，再改前处理。不能把平壁四方向公式直接套到曲面。
3. 依[实际步序](IBM/PARALLEL_SCHEDULE.md)在最细子步旧态采样，目标槽由原唯一写入者按固定顺序以 FP64 合并，编码一次。壁面承受流体冲量的反作用，载荷与力矩都用最终实际交换量。核对质量、法向通量、局部切向冲量和全局动量收支。未通过前保留 resolved。

## 5. A6 零方程 VLES

本节仅保留研究设想，当前不分配实施任务、配置键或验证资源。

沿用 [Han & Krajnović 式 (4)、(6)](https://publications.lib.chalmers.se/records/fulltext/local_153097.pdf)。原文采用输运闭合。以下代数方案属于独立研究，尚未冻结。

1. 先离线做量纲和极限表。候选 `νt = Fr ℓm² |S|`、`Lc=Cx h`、`Li=k^(3/2)/ε`、`LK=(ν³/ε)^(1/4)`。正尺度下 `Fr=min(1,[expm1(−βLc/LK)/expm1(−βLi/LK)]^n)`。零应变或零混合长度先返回零涡黏度。无效尺度报告原因。测试用 β=0.1、n=2 只用于检验公式。
2. 若用 `k=Ck ℓm² |S|²` 和 `ε=Cε ℓm² |S|³`，则 `Li=(Ck^(3/2)/Cε) ℓm`。独立的外层尺度仍需给定。先分别定义无壁 TGV 的物理参考长度、通道半高及壁距限制、尾迹区不依赖最近壁面的长度候选。没有自由剪切区闭合之前不接入通用模式。禁止简单把积分尺度设成固定格数或对 Smagorinsky 再乘 Fr。
3. 固定物理状态扫格距，检查 Fr 有界单调、粗网格饱和、细网格衰减，以及两个指数自变量都小时 n=2 的平方律。评估局部 τ 隐式方程正根存在性、唯一性、迭代代价及分层界面耗散。不可用截断掩盖无解。
4. 以相同网格、壁面律、采样点和统计窗对比 WMLES。考察耗散、速度剖面、尾迹、阻力、单步时间和显存。如果没有可复现的精度或成本优势，保留研究状态。

## 6. 测试与放行

| 阶段 | 运行范围 | 放行依据 |
| --- | --- | --- |
| A5 输入与关闭模型 | 输入失败、T08、T10、T17、T75、T77、lbm3d_aa_double_buffer_contract | 缺省、显式 laminar、Cs=0 对照原版，1000 步双缓冲参考，跨分区重启一致，改模型参数拒绝续算 |
| A5 单层与强迫 | 新单格设备测试、T08、T11、T13、T14，触及 Halo 加 T18 | 关闭路径原判据。启用模型后单独构造奇偶步参考与正性、守恒、1／2／4 卡逐位检查。层流解析误差只用于原路径 |
| A5 分层与 IBM | T27、T28 结构及薄层、T29、T30、T31、T33、T34、T71 | 复核原门槛，另加开启模型的均匀与跨层剪切、采样和 AA 碰撞对照。T28 低分辨率历史失败单列 |
| 海绵及特殊边界组合 | 依改动运行 T19、T21、T24、T61、T62、T65 及海绵排力、响应、稀疏合同 | 源项时间语义、零强度一致、正强度排力和波反射。未支持组合在推进前拒绝 |
| A7 平壁 | 六面单格、T13、T14、湍流通道 | 先通过冲量收支，再验壁面统计。旧方管不能代替湍流通道 |
| A7 曲面 | T33、T34、T71，多次反射与载荷专项。改 EB2 或包另跑 T69、T70 | 一次与多次反射、峰值内存、质量、力矩、正性及跨卡一致。球体物理验收独立执行 |
| A6 暂缓 | A5/A7 对应矩阵及同网格 WMLES 对照 | 附长度和闭合常数、局部求解失败计数与独立验证结果 |

每批按 [AGENTS.md](../AGENTS.md) 补齐实际受影响门槛。当前工作区的包、断点和测试版本以实施时匹配的源码为准。所有性能与数值记录须注明提交、源码清单、测试输入、构建与机器配置。

### 物理试验建议

- **周期 TGV**。沿用项目 Re=1600 定义，先 64³、128³、256³，比同构建 laminar 与 Cs=0.10 的动能、总耗散及峰值时刻。冻结参考曲线版本。能谱需独立按壳归约后输出，不写整场。先重建三阶平衡态基线，禁止借用二阶验收结论。
- **平行板通道**。参考 [Moser、Kim、Mansour 通道 DNS](https://turbulence.oden.utexas.edu/MKM_1999.html) 的名义 Reτ=590，按数据头实际值 587.19 设置。试算取半高 δ=1，流向、法向、展向长度 6、2、3，起始 h=1/32 与 1/64，网格 192×64×96 和 384×128×192。试取 uτ=0.004、ρ₀=1、ν=uτδ/Reτ≈6.81210511×10⁻⁶、体积力密度 Fx=ρ₀uτ²/δ。首格中心目标 y⁺ 分别约 9.2、4.6。该盒宽和低黏度需做域宽、稳定性及 Ma<0.3 检查。准备可复现的三维扰动并记录种子，先确认持续湍流，不能用无扰动层流启动结果代替。
- **统计与判据**。两壁分别按实际面积归约。固定驱动力下平均剪切受整体动量平衡约束，另验体积平均速度、摩阻系数、U⁺ 与雷诺剪切剖面。拟在统计稳定后至少取 10 个 δ/uτ，分 5 窗，检查窗均值和不确定度；未收敛则延长。首轮建议体积平均速度误差 ≤5%、摩阻系数误差 ≤10%、两侧平均剪切与驱动力收支误差 ≤1%（含窗内动量变化）。对比采样高度和加密敏感性，统计达标不替代局部守恒。数据来源及复算方法见下节。
- **分离流**。先按既有[球体验收协议](../Benchmarks/RefinedSphere3D/ACCEPTANCE.md)保留原模型回归，再独立选取有公开载荷、壁压与尾迹数据的高雷诺数工况。低 Re 小球不验证高 Re 壁面律。

### 通道参考数据与复算

已从 [UPM 的 MKM 1999 镜像](https://torroja.dmt.upm.es/turbdata/agard/chapter5/PCH10/chan590/profiles/) 核对 1998-12-15 生成的两个半通道文件，均为 129 行，距壁位置与 y⁺ 逐行配对。速度按 uτ 归一化，应力按 uτ² 归一化。按非均匀坐标梯形积分得 Ub⁺≈18.65393，Cf=2/(Ub⁺)²≈0.00574764。试算目标 Ub≈0.07462。数据中的 R_uv 是速度协方差，比较负雷诺剪切时取负号。WMLES 统计应分开报告已解析和建模剪切。原始文件不随代码分发。

在空临时目录中复算。校验和不一致时先核对版本和行尾格式。

```sh
set -e
url=https://torroja.dmt.upm.es/turbdata/agard/chapter5/PCH10/chan590/profiles
for file in chan590.means chan590.reystress; do
  curl -fsSL "$url/$file" -o "$file"
done
shasum -a 256 -c <<'HASH'
1dfe3ffc6de411c8c137add2e7276d7f8f96f5506266fe1d484d456a66bd5972  chan590.means
b721acac981f8e095e54213ceb623a59a84e3085e1027917c09722a9084bb112  chan590.reystress
HASH
python3 - <<'CHECK'
from pathlib import Path
from math import fsum

def read(name):
    lines = Path(name).read_text().splitlines()
    return [list(map(float, row.split())) for row in lines
            if row.strip() and not row.startswith("#")]

mean = read("chan590.means")
stress = read("chan590.reystress")
assert len(mean) == 129
assert [r[:2] for r in mean] == [r[:2] for r in stress]
bulk = fsum((b[0]-a[0])*(a[2]+b[2])/2 for a, b in zip(mean, mean[1:]))
print("Re_tau, Ub+, Cf", mean[-1][1], bulk, 2/bulk**2)
CHECK
```

### 性能与交付

按 [T16](../Benchmarks/SquareDuctScaling/README.md) 原版与新 laminar 同布局对照，再在同一新版比较模型开销。128／256／512，1／2／4 卡，10 步预热、20 步纯推进，交错三轮。记录原始时间、中位数、节省率及 2／4 卡强弱效率。512 强扩展为 512×1024×512。固定 MPI 参数、GPU 映射及分块。比较工具需先核对模型标识，跨模型比较显式标记。另在通道和 Surfel 算例按相同时间窗比较壁面成本，不把 T16 的四壁交线当作首版平壁支持范围。

单独用 T74 检查实际 rank 的有效格数、采样点数、跨 rank 字节、等待与峰值内存。多层按子步累计，区分空 rank 和硬件差异。验收目标为关闭模型无新增常驻场、无新增每步通信，局部 LES 无新增 Halo。记录寄存器、局部内存溢出和单步开销。新性能差异超出重复波动时，归因后再放行。生产关闭测试钩子复建。跨节点性能另验。
