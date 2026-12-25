# 固定 EB2 和单遍入射后的再入射验证

**保留单遍 J 为基准，壁面律独立选择。** 两种针对法向应力的再入射修正都在 D96 的无过滤启动失效，均不替换 J。PGE-WM 配合 J 在三档网格的两种原始启动中均通过，压力与动量联合验收尚未通过。仅为开发验证。

## 实现边界

- 几何统一由 CPU 预处理的 AMReX EB2 和 V24 包提供。移除距离场导出、文件读取、替换法向与壁距、扩展作用带以及相关运行脚本。CPU 几何实现和对应构建规则与分支基线一致。旧参数只用于拒绝过期输入。普通反射可以显式只读观察 EB2 切格，不向求解器安装壁面模型。[旧几何数据](results.md)仅保留历史含义。
- 原有物理到达路由、分方向单遍收集、面积分配、静止分量和 AA 写入保持原样。独立试验入口同时指定 `test.wall_law=spalding|pge` 和 `test.incident_return=j|quadratic|bounded|residual|deviatoric`。省略壁面律选 Spalding。选择再入射后自动开启曲壁试验。旧版离散对照和失败候选均需显式选择。生产默认未改变。
- PGE-WM 适配（归档 `PressureWallLaw.H`）复用既有压力梯度与对数律（归档 `FacetFriction.H`）。每个物理面元按当前碰撞后密度 $p=\rho/3$ 求切面梯度，为所有接收任务提供同一份未加权目标应力。目标由原有面积和过渡权重施加一次，不经过旧版面元混合或方向修正。分环时间积分读实际选用的目标，瞬时 y+ 和 targets 快照仍为 Spalding 参考。PGE 使用 Spalding 判定黏性过渡，$y^+\le5$ 保留原律，$5<y^+<35$ 平滑过渡，之后为逆压梯度修正对数律。零压梯度也可能与 Spalding 不同。没有薄壁连通和跨分区邻面交换，仅限本批单进程光滑球体和通道。多进程显式拒绝。

## 重构对照

在[二阶参考](incident_results.md)相同的到达积分、切向投影、局部参考态及激活权重下，只分离切向响应 $s_r=-T\sum_q(c_q-\bar c)r_q/B$。令 $R=6\lambda\sum_q b_q \big((c_q-\bar c)\cdot s_r\big)(c_q\cdot n)^2$。这里 $\lambda$ 为原有激活权重，$R$ 只含入射残差，不含局部平衡项。两种修正均不改原有质量、一阶矩、法切混合应力和壁面律目标。

| [再入射模板](../../Source/IBM/IncidentReturn.H) | 叠加的二阶矩 | 需要验证的假设 |
| --- | --- | --- |
| residual | $-Rnn^T$ | 单独消除残差法向应力能否保持曲壁稳定 |
| deviatoric | $-R(3nn^T-I)/2$ | 切平面等分补回，保持二阶矩的迹是否有帮助 |

[局部矩验证](../../Tests/IBM/IncidentContract.H)覆盖六个轴向平面双切向镜面与法向 (0.6,0.8,0) 的斜面。后者固定局部状态，分别施加负、零、正三种扰动，校验全部九个二阶张量分量。移除的法向响应幅度 7.598×10⁻⁵，张量偏差低于 1×10⁻¹¹。均匀启动高 Re 通道的最大压力差和横流速度不超过 4.60×10⁻⁸ 和 6.51×10⁻⁸，独立壁面律剪切差不超过 3.57×10⁻¹²。四组各含三档稳态、三档衰减和四种切格位置的启动，见 [Spalding 残差](evidence/eb2-chan-incident-residual.json)、[保持迹](evidence/eb2-chan-incident-deviatoric.json)、[PGE-J](evidence/eb2-chan-pge-j.json)、[PGE 残差](evidence/eb2-chan-pge-residual.json)。

## 球体原始启动

Re=100,000，来流 0.1，运动黏度 0.000012，$C_s=0.16$，四层，固定匹配网格，Ut/D=1。shape0、原始未隔离初值，s0 保留混合剪切，s1 过滤对应非平衡应力。记录全层所有格逐子步的最大 Ma，含零体积格。Spalding-J 的 D72 与 D96 对照复用[旧 J 记录](support_results.md)，其余为本轮实测，不能把旧 J 的三档长窗当作本轮结果。

| 壁面律与重构 | D48 s0 | D48 s1 | D72 s0 | D72 s1 | D96 s0 | D96 s1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spalding-J | [0.291998](evidence/eb2-incident-j-D48-s0.json) | [0.276885](evidence/eb2-incident-j-D48-s1.json) | 0.298435 | 0.275955 | 0.299274 | 0.288405 |
| PGE-J | [0.291369](evidence/eb2-pge-j-D48-s0.json) | [0.273794](evidence/eb2-pge-j-D48-s1.json) | [0.297684](evidence/eb2-pge-j-D72-s0.json) | [0.274284](evidence/eb2-pge-j-D72-s1.json) | [0.298918](evidence/eb2-pge-j-D96-s0.json) | [0.285634](evidence/eb2-pge-j-D96-s1.json) |
| Spalding 残差 | [0.292377](evidence/eb2-incident-residual-D48-s0.json) | [0.272713](evidence/eb2-incident-residual-D48-s1.json) | — | — | [0.301689](evidence/eb2-incident-residual-D96-s0.json) | — |
| Spalding 保持迹 | [0.292245](evidence/eb2-incident-deviatoric-D48-s0.json) | [0.272749](evidence/eb2-incident-deviatoric-D48-s1.json) | — | — | [0.302772](evidence/eb2-incident-deviatoric-D96-s0.json) | — |
| PGE 残差 | [0.291737](evidence/eb2-pge-residual-D48-s0.json) | [0.271674](evidence/eb2-pge-residual-D48-s1.json) | — | — | — | — |

16 组中两组未过 Ma 门槛。所有组最小分布大于 0.01007。局部附加质量与动量最大偏差按整格体积归一后分别低于 2.43×10⁻¹⁷ 和 3.26×10⁻¹⁷。最大相对收支残差低于 4.16×10⁻¹⁰。没有限速、裁剪或算域收支反馈。s0 中，二阶参考峰值 0.299715，残差修正第 135 步首次超限，保持迹后提前至第 128 步。两者峰值都在第 156 步 (758,817,768)。只保持迹不足以避免超限。不同网格没有统一的单调收敛趋势。

[逐格归类](evidence/eb2-peak.json)从 V24 几何及实际采样清单（归档 `eb2_peak.py`）恢复 82,600 个入射格及对应网格的取样格。两种失效分别有 37 和 56 个超限层步，每组仅有两个位置成为当步峰值。所有这些已记录峰值均不在切格、正反射支撑格或牵引分担格中。最严重位置的体积分数是 1，格心到理想球面约 2.406h。按忽略固体的 D3Q19 最短格速路径，它距最近切格两步，距最近入射格和最近取样格各一步。该检查使用每层每步的最大值，不能据此排除其他格同时超限。它排除了峰值由该格直接施加壁面牵引的解释。尚未分解各条上游链路的贡献。停止这两种投影试验，后续由再入射模块复核峰值格前一时刻的方向通量与 AA 迁移，区分几何反射、普通迁移和局部碰撞。

## 壁面律和载荷独立对照

切换为 D48 法向对照组，shape1、s1、黏性过渡、质量投影、零体积格隔离和静止初值，保持相同的 J、几何与取样。Ut/D=25 共 12,000 细步。压力和剪切从后半窗逐面元积分，径向动量从 15、20、25 三个时刻按切格流体体积加权。压力差为静压与法向动量交换的阻力系数之差，两种估计都没有外部真值。

| Re=100,000 | 最大 Ma | 径向动量 RMS | 18 环 ΔCp RMS | 静压 CD | 法向 CD | 静压减法向 | 剪切减目标 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Spalding-J，前轮](evidence/incident-loads-rings.json) | 0.272526 | 0.020756 | 0.102061 | −0.141921 | +0.039054 | −0.180974 | 0.003670 |
| [PGE-J，本轮](evidence/eb2-pge-j-D48.json) | 0.272381 | 0.020669 | 0.101491 | −0.135331 | +0.042945 | −0.178276 | 0.003657 |

分环内部一致性略有改善，压力积分仍然异号。PGE-J 的迎风和背风两半分别贡献 −0.089715 和 −0.088562。总阻力系数从 0.072025 变为 0.085425，方向正确性不能从速度或内部差值判断。在完全激活的面元上，实际剪切相对选定目标的轴向绝对误差积分系数为 5.05×10⁻¹⁵，完全激活面积占比约 95.26%。这与全表面的剪切差定义不同。[Re=250，关闭 SGS](evidence/eb2-pge-j-low.json) 时没有激活压力梯度项，PGE-J 总阻力系数 0.713873。未声称任何一种壁面律物理精度更高。

## 复验和限制

[构建和入口核对](evidence/eb2-artifacts.json)包含源码和二进制摘要、CPU 建包、无钩子普通反射、无壁面律切格观察、旧参数拒绝及 PGE 多进程拒绝结果。FP32 分布存储、FP64 计算，V100，单进程单卡，分区检查使用两张卡。构建 03 用于 J、residual 及 PGE 矩阵，04 增加保持迹试验、去掉测试向量长度窄化、完善显式选律入口。04 复测两种壁面律各两项 D48 J 启动，省略旧黏度开关后[每项 1,024 行逐行一致](evidence/eb2-repeats.json)。Spalding-J 两项也分别与上一轮单遍 J 完全匹配。[分区复核](evidence/eb2-part.json)使用 04 的 Spalding-J、D48、s1、静止并隔离零体积格，0、1、2、10 粗步四层 19 分量的单卡和双卡 SHA-256 均相同。没有将此结论外推给 PGE。

使用[独立试验夹具](incident_results.md)及既有归档对照，在新的试验目录运行。base 为本目录的绝对路径，hooks 为 GPU 验证构建目录。启动脚本带 --solver 时实跑，不带时只读。重跑所有失效候选时请分别检查返回码，D96 s0 两个已知失效会保存数据并返回 1。解析通道和球体长窗复用已有启动包，先运行对应 shell 脚本。单卡必须从已分配设备中选择。

```bash
solver="$hooks/lbm3d_refined_surfel_contract"
python3 "$base/eb2_study.py" startup pge-j --d 96 --stress 0 --solver "$solver" > eb2-pge-j-D96-s0.json
bash "$base/channel.sh" "$hooks" "$PWD" "$PWD" pge-j
python3 "$base/eb2_study.py" channels pge-j > eb2-chan-pge-j.json
bash "$base/match.sh" "$hooks" "$PWD" pge-j-D48
python3 "$base/eb2_study.py" loads pge-j > eb2-pge-j-D48.json
bash "$base/match.sh" "$hooks" "$PWD" pge-j-low
python3 "$base/eb2_study.py" loads pge-j --low > eb2-pge-j-low.json
python3 "$base/partition.py" "$solver" "$PWD/d48" "$PWD/eb2-part" \
    --sample-height 1 --rest-solid --nu .000012 --incident j --share-traction \
    --arrival-fraction 1 --return-time 0 --project-shear 4 > eb2-part.json
```

试验驱动（归档 `eb2_study.py`）的 incident-j、incident-residual 和 incident-deviatoric 使用 Spalding，pge-j 和 pge-residual 使用 PGE。分区脚本需分配两张卡并映射两个不同设备。峰值归类需已有 mean-D96/matching.geometry、两份 D96 失败原始日志和对应 JSON。未复跑整套回归选择器列出的 34/79 个调度任务，未验证重启、非光滑壁面、运动壁面、分离流和生产规模性能。保留失效数据和独立物理验收缺口，未定版。

## 试验前约定

开发树 codex/curved-wall-wmles，19b69947 和已有未提交工作。T1 定向试验，最多两张卡，球直径最多 D96。仅验证程序显式选用，生产默认和 V24 几何不变。保留旧实现、对照日志、失效记录及历史归档。

- 固定 EB2，移除替代几何、扩带和外部样本文件。保留关闭壁面律时按 EB2 读切格的探针。复核 CPU 建包、普通反射及旧参数拒绝。单遍 J 在 D48 两种原始设置要求状态、载荷、收支与上一轮同算法逐行相同。
- 分开选择 Spalding、PGE-WM 与再入射模板。检查压力梯度符号、零速度、两种激活状态和每面元一次施加，分环使用对应的未加权目标。PGE 的邻面梯度先限定单进程的光滑球和平板，跨分区缺少邻面数据时拒绝。用独立通道校核零梯度和黏性极限，记录实际剪切差。避免把更换壁面律的收益归给再入射。
- 针对非平衡响应改变法向应力的问题，只去除入射残差在真实方向支撑上造成的法向二阶矩，保留已有均匀切向平衡项。用二阶参考作同题对照，旧 J 作独立基准。要求平板双切向镜面、斜面受控扰动下的法向二阶矩、附加质量及三分量动量、混合应力差均小于 1e-11。均匀通道压力偏差、横流速度低于 1e-6。
- 按原始 D48 双启动和最接近上限的 D96 无过滤启动核对，四层所有状态逐子步 Ma 严格小于 0.3，密度和分布为正，收支相对误差不超过 1e-9。通过后在同一 D48 法向组 Ut/D=25 比较分环压差、压力积分差绝对值、切格径向动量、剪切差及峰值。任一关键指标恶化即不替换。检查单、双卡 AA 有效区 19 分量，保留未通过和未测项。未使用算域反馈或限幅。

## 首个反例后的补充约定

D96 s0 的 residual 在第 135 步超限。该修正同时改变了非平衡二阶矩的迹。仅再做一组保持迹的偏应力对照 deviatoric，以同一入射残差、参考态、Spalding 和激活因子求解。去掉相同法向分量，同时沿切平面平均补回其迹，不引入可调权重。斜面必须同时满足法向矩、混合应力和迹的解析变化，门槛仍为 1e-11。D48 双启动及 D96 s0 仍用相同判据。如仍超限，停止该投影路线，不按超限位置或总阻力选择混合系数。PGE-J 在 D96 s0 通过，另做黏性极限和 D48 法向长窗，单独判断壁面律影响。
