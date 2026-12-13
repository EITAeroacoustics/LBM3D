# P2-IBM 球体物理验收协议

以下误差和敏感性阈值是本项目的工程放行门槛，不是文献规定的容差。`T34` 的短程整场逐位一致只证明并行数值数据流一致，不能替代 V18 球体物理验收。

## 参考量和计算口径

- [Kim–Kim–Choi (2001)，表 II](https://electronicsandbooks.com/edt/manual/Magazine/J/Journal%20of%20Computational%20Physics/Volume%20171/1/6.pdf#page=17)给出球体 Re=250 稳态非轴对称的 `C_D=0.701`、`C_L=0.059`；[Johnson–Patel (1999)](https://user.engineering.uiowa.edu/~me_260/2024_Spring/Chapter%203/flow-past-a-sphere-up-to-a-reynolds-number-of-300.pdf)和 [Kim–Choi (2002)，表 1](https://electronicsandbooks.com/edt/manual/Magazine/J/Journal%20of%20Fluid%20Mechanics/2002%20Volume%20461/S0022112002008509.pdf#page=7)用于交叉核验。两篇 Kim 论文属于同一研究组，不视作独立数值方法。
- `C_D=F_x/(0.5ρ₀U∞²πD²/4)`；横向升力取后期平均向量的模 `C_L=|⟨(F_y,F_z)⟩|/(0.5ρ₀U∞²πD²/4)`，不能以瞬时模长的时间平均代替。`t*=tU∞/D` 使用实际粗层时间步。球体流体侧载荷、零点、面积、时间采样和符号必须在每份结果中记录。
- 当前算例是 x 入口／出口、y/z 周期，球心上游 `8D`、下游 `24D`、到侧面 `8D`。文献的远场几何与边界不同；原始载荷接近参考值仍须经过下面的独立边界敏感性检查。

## 先验放行门槛

1. **数值与稳态**：保留 0／1／2／10 粗步 × 1／2／4 rank 的全层有效区 19 分量逐字节检查、质量和动量账本。Re=250 预置后期窗口 `t*=100–150`，分为两个 `25D/U∞` 子窗；两段平均 `C_D` 相对差不超过 0.5%，横向升力平均向量差的模不超过 0.002，且载荷无持续周期振荡。若未达稳态，延长 `50D/U∞` 后检查预先规定的最后 50 单位窗口，不在已有历程中挑选有利窗口。非轴对称升力方向允许随初始扰动旋转，比较向量时先核对同一案例的坐标定义。
2. **物理量**：最终最细有效网格的原始值需满足相对 `C_D=0.701` 不超过 5%、相对 `C_L=0.059` 不超过 10%；不以外推值取代原始值。迎风附着区 `-0.9≤n_x≤-0.2` 的近壁切向速度按流体体积分数分组，并与外侧完整流体格配对；`α≥0.01` 的逆向速度不得形成系统性的区域：负值流体体积占比低于 1%，且没有跨相邻分辨率持续存在的幅值低于 `-0.01U∞` 的成片逆向速度。`α<0.01` 单独报告最小速度和正性，不由体积占比较小而忽略稳定性。
3. **网格及球面**：至少三档最细格宽，固定 Re、Ma、物理域、无量纲初始扰动及以 `D` 归一的各层补丁。最后两档原始 `C_D` 差不超过 2%、`C_L` 差不超过 5%，近壁逆向速度占比应随细化消失或低于上述门槛；非单调、无稳定趋势时不以 Richardson 外推放行。单独改变球面剖分，要求 `C_D` 变化不超过 1%、`C_L` 不超过 3%。
4. **界面及外边界**：分别移动 L3 上下游界面、改变横向周期宽度、入口距离、出口距离及出口缓冲层宽度，其他条件尽量固定；各项对后期 `C_D` 的影响不超过 1%、对 `C_L` 不超过 3%。移动补丁若改变初始扰动的离散采样，须保持相同物理扰动并记录差异，不能把所有载荷差归因于界面。性能只作为资源和可扩展性记录，不抵消物理偏差。

通过 Re=250 后再执行 Re=100、Re=300：Re=100 检查稳态轴对称、阻力及回流长度；Re=300 等周期振幅稳定且后期至少覆盖五个完整周期，再检查均值、振幅与 Strouhal 数。[Fornberg (1988)，原文表 2、印刷页 478](https://www.colorado.edu/amath/sites/default/files/attached-files/jfm_88_sphere.pdf#page=8)的 Re=100 尾流长度是**从球心起算的 `2.747R`**，同一行的 `1.818R` 是尾流宽度。球尾在球心后 `1R`，且 `D=2R`，故球尾至回流终点为 `(2.747−1)/2=0.8735D`；不要把尾流宽度或球心起算长度直接当作球尾后长度。[同文表 4、印刷页 487](https://www.colorado.edu/amath/sites/default/files/attached-files/jfm_88_sphere.pdf#page=17)给出更精确的 Re=100 `C_D=1.0852`，表 2 的三位小数 `1.085` 与其口径一致。[Johnson–Patel (1999)，印刷页 42–43](https://user.engineering.uiowa.edu/~me_260/2024_Spring/Chapter%203/flow-past-a-sphere-up-to-a-reynolds-number-of-300.pdf#page=24)的 Re=300 `C_D=0.656`、平均有符号 `C_L=−0.069`、两者振幅 `0.0035/0.016`、`St=0.137`，以及 [Kim–Kim–Choi (2001)](https://electronicsandbooks.com/edt/manual/Magazine/J/Journal%20of%20Computational%20Physics/Volume%20171/1/6.pdf#page=17)的 Re=300 `0.657/0.067/0.134` 均为参考数据；不同横向坐标取向须先对齐，不能把升力均值向量与振荡主轴混用。不预设从初始场到周期解的固定步数。若 Re=250 的任一门槛未过，记录失败原因并先改进数值方法，不将后续工况的试算称为验收。

Re=300 从初始场启动的长程诊断先运行至 `t*=250`，预先固定 `t*=130–250` 为候选统计窗口：一项[三维球体数值研究](https://www.repository.unipr.it/bitstream/1889/5746/1/Phd_Thesis_Ricci_Njit-compressed.pdf#page=145)采用总 `t*=250`、最后 120 时间单位统计；同类[固定球体 IBM 研究](https://www.turbulencesimulation.com/uploads/5/8/7/2/58724623/2021_laizet_amm.pdf#page=14)从带小扰动的初场运行至 `t*=400`。[Johnson–Patel (1999)](https://user.engineering.uiowa.edu/~me_260/2024_Spring/Chapter%203/flow-past-a-sphere-up-to-a-reynolds-number-of-300.pdf#page=24)的 Re=300 则从已周期化的 Re=280 解启动，其 `t*=100` 图示不能作为本案例从初始场启动的总时长依据。`St≈0.134` 时最后 120 时间单位约含 16 个脱落周期；仍须检查周期数、前后半窗均值、逐周期振幅和周期的漂移。若未稳定，当前无续算状态的案例须按事先记录的更长末窗从初始场重算，不因达到 `t*=250` 自动放行。当前 D96 案例每个粗步推进 `1/120` 个 `t*`，所以总步数为 30000，候选窗口从第 15600 步开始。
