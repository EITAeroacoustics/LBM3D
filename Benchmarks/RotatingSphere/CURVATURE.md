# A02-8 · 曲面剪切重构与旋转壁面散射的数学闭合

2026-12-14，第一阶段。研究固定几何、惯性系中直接指定旋转球壁速的路线 A。本文只推导数理条件并做有理数验算。A03/A04 保持暂停。

**结论。** [A02-7 平面公式](AFFINE.md)描述局部一阶剪切。在二次空间展开下，给定壁速、曲率和两个壁面剪切分量仍不够。还须恢复剪切沿面的变化和法向二阶导数，并在散射时保留随方向、接触时刻而变的奇次项。单个等效壁速一般无法产生这个响应。

|问题|本轮能确定的结果|适用边界|
|---|---|---|
|如何恢复壁面剪切|碰撞前完整非平衡应力的空间变化可给出速度 Hessian，再外推至壁面|同一无散二次场，采样点足秩|
|如何生成出射|用整步内的接触时刻构造与直达传播相容的逐事件增量|定常、线性化 BGK、二次速度和一次密度扰动|
|如何保留局部质量收支|同一制造场自动闭合。不同位置的数据可用离散旋度与三边循环保证共享通量兼容|从实测壁面数据构造相容的全套共享值仍待验证|
|如何判断力矩|分开物理牵引、接触角冲量、出发重构和到达归并|仅完成解析基准和记账推导|
|能否恢复生产接入|暂不能|真实 EB2 曲面、变梯度、有限速度正性和演化稳定性尚未验证|

## 1. 先固定法向、位置和近似阶次

取输运格宽和时间步为 1，D3Q19 的 $c_s^2=1/3$，细格宽 $\delta=1/N$。碰撞在整步开始，接触步内不再碰撞。使用与项目一致的流体侧外法向，指向固体。

$$
r=x-C,\quad e=r/|r|,\quad B=C+Re,\quad n=-e,\quad
P=I-nn^T,\quad \ell=R-|r| .
$$

R 为球半径，C 为球心，B 为解析球面上的点，流体侧 $\ell<0$。固定 B 做展开时，n 和 P 都在 B 处计算。真实刚体壁速的延拓为 $u_b(x)=\Omega\times r$，相对速度场为 $w=u-u_b$。此处只做速度分解，求解仍在惯性系中进行。

B、EB2 重建片心、路径半程点 h、输运格流体质心 X 是四个不同位置。解析球面定义制造真值。真实输运仍须来自 [EB2 路径](../../Source/Preprocess/EbTransport.cpp)，不能把 h 强行投到球面后继续使用旧路径矩。特别是 h 即使位于解析球内也只是求积点，涉及光滑延拓的选择。

区分两种近似。**空间二次**保留速度关于位置的二阶导数。**振幅一次**只保留速度和密度扰动的一次项。下文的三次方向多项式属于空间二次、振幅一次，与项目三阶平衡态中的速度立方项来源不同。

## 2. 无滑移条件能确定多少导数

### 2.1 球面局部展开

写 $x=B+y+sn$，其中 $Py=y$。记 $g=\partial_n w(B)$，$b=\partial_{nn}w(B)$，$M y=P D_\Gamma g[y]$，$D_\Gamma$ 表示沿球面的环境空间导数。无滑移使切向导数为零，不可压条件给出

$$
w(B)=0,\qquad \nabla w(B)=gn^T,\qquad n\cdot g=0 .
$$

沿球面切向 $t$ 有 $D_tn=-t/R$。对 $n\cdot g=0$ 求导得 $n\cdot D_\Gamma g[y]=(g\cdot y)/R$。沿球面曲线对 $w=0$ 求两次导数，得到 $\nabla^2w[y,y]=-g|y|^2/R$。刚体速度的 Hessian 为零。因此

$$
\boxed{\displaystyle
 w(B+y+sn)=
 sg-\frac{|y|^2}{2R}g
 +s\left(My+n\,\frac{g\cdot y}{R}\right)
 +\frac{s^2}{2}b+O(|x-B|^3) .}
$$

这里的 s 是相对固定切平面的法向坐标。用最近球面点和有符号距离时，同一展开变为 $w(x)=\ell g(B(x))+\ell^2 b(B(x))/2+O(\ell^3)$。两种写法中的曲率已分别包含在显式项和最近点变化里，不能重复相加。

再对展开取散度和拉普拉斯，

$$
n\cdot b=-\operatorname{tr}M=-\operatorname{div}_\Gamma g,\qquad
\Delta u=b-2g/R.
$$

所以当 g 已知时，二阶部分仍含切平面上 $2\times2$ 的 M 和 $Pb$ 的两个分量。不可压约束只确定 b 的法向分量。对定常、无力、线性 Stokes 局部模型，若压力梯度也已知，可再用 $\nu\Delta u=\nabla p/\rho_0$。有限转速下需恢复材料加速度等项，不可无条件套用这一关系。

### 2.2 壁面与离壁应力不同

令 $S=\nabla u+\nabla u^T$，固定 B 及法向，沿法线有

$$
PS(B)n=g,\qquad
PS(B+\ell n)n=g+\ell(Pb+g/R)+O(\ell^2).
$$

其中 $g/R$ 来自梯度的转置项。只按切向速度对法向求导会漏掉它。若能取得同一法线上的**点值**，还可消去 $Pb$，

$$
g=\frac{2Pw(B+\ell n)/\ell-PS(B+\ell n)n}{1-\ell/R}+O(\ell^2).
$$

该式在 $\ell=0$ 不直接求值，对噪声有 $1/|\ell|$ 放大。切格存储的是平均量，第 5 节给出所缺的几何矩。

### 2.3 旋转球解析基准和符号

无界静止流体、定常 Stokes 极限的速度与流体作用于球的力矩见[剑桥大学流体力学例题第 22 题](https://www.damtp.cam.ac.uk/user/tong/books/examples/f2.pdf#page=7)。取 $U_B=\Omega\times(B-C)$，

$$
 u(x)=\left(\frac{R}{|r|}\right)^3\Omega\times r,\qquad
 w(B+\ell n)=U_B\left[(1-\ell/R)^{-2}-(1-\ell/R)\right].
$$

直接求导，

$$
 g=3U_B/R,\quad b=6U_B/R^2=2g/R,\quad
 D_\Gamma g[y]=3\Omega\times y/R,\quad
 PS(B+\ell n)n=(1-\ell/R)^{-3}g .
$$

例如离壁距离为 $0.1R$ 时，直接拿离壁应力当壁面应力只能得到真值的 $1/1.1^3\approx75.13\%$。这个比例只对该解析场成立。

流体给球的切向牵引是 $-\mu g$。用 $\int ee^T\,dA=(4\pi R^2/3)I$ 积分得

$$
T_C=\int (B-C)\times(-\mu g)\,dA=-8\pi\mu R^3\Omega,\qquad
-\Omega\cdot T_C=8\pi\mu R^3|\Omega|^2 .
$$

这与[工况生成器](conditions.py)的符号一致。解析球只作独立参照，不能在未知流场里先指定这一力矩再做拟合。

## 3. 使曲面制造场与离散 BGK 一致

### 3.1 一个精确的二次制造解

在固定 B 处截断第 2 节的展开，得到同一个二次速度多项式 U。对整个待验支撑使用同一多项式。取一次密度扰动 $\pi=(\rho-\rho_0)/\rho_0$，物理压力扰动为 $\rho_0\pi/3$。要求

$$
\nabla\cdot U=0,\qquad
\nabla\pi=(\tau-\tfrac12)\Delta U,\qquad \tau>\tfrac12 .
$$

旋转球 Stokes 场在固定 B 处的二次 Taylor 多项式调和，可令 $\pi=0$。它在壁点匹配到二阶，不是全空间的旋转球解析解。若换一个 B 就换一次多项式，以下跨链路证明须重新检查。

设 $F_c=f_c/(\rho_0 w_c)$，$E_c=1+\pi+3c\cdot U$，$D=c\cdot\nabla$。定常流移与 BGK 要求 $e^D F_c=F_c^*=F_c-(F_c-E_c)/\tau$。在二次多项式空间内 $D^3E_c=0$，因此直接求逆得到

$$
\begin{aligned}
 F_c &= E_c-\tau DE_c+\tau(\tau-\tfrac12)D^2E_c,\\
 F_c^*&= E_c-(\tau-1)DE_c+(\tau-1)(\tau-\tfrac12)D^2E_c .
\end{aligned}
$$

这两式同时满足局部质量与动量自洽。记 $H_{i,jk}=\partial_{jk}U_i$，$H[c,c]_i=\sum_{jk}H_{i,jk}c_jc_k$，$\chi_c=c\cdot H[c,c]$。有 $D^2E_c=3\chi_c$。利用 D3Q19 二、四阶各向同性，

$$
\begin{aligned}
\sum_c w_c(F_c-E_c)&=-\tau\nabla\cdot U=0,\\
\sum_c w_c c(F_c-E_c)&=
\frac{\tau}{3}\big[(\tau-\tfrac12)\Delta U-\nabla\pi\big]=0,\\
\Pi^{neq}&=\rho_0\sum_c w_c cc^T(F_c-E_c)=-\rho_0\tau S/3.
\end{aligned}
$$

最后两行已用 $\nabla\cdot U=0$。这些是线性化定常二次场的精确等式，不宣称任意非定常 BGK 状态满足同一应力关系。

### 3.2 新增的方向信息到底在哪里

碰撞前的非平衡奇部为

$$
O_c=\tfrac12[(F_c-E_c)-(F_{-c}-E_{-c})]
   =-\tau c\cdot\nabla\pi+3\tau(\tau-\tfrac12)\chi_c .
$$

故已知 $\nabla\pi$ 时可从奇部直接取得离散方向上的 $\chi_c$，也可从 H 算出它。两者可互相验算。调和情形下 $\sum w_c\chi_c$、$\sum w_c c\chi_c$、$\sum w_c cc^T\chi_c$ 都为零，但逐方向 $\chi_c$ 可以非零。仅匹配质量、动量和六个二阶矩无法检出这个误差。$\tau=1$ 时碰撞后非平衡信息消失，取矩应在碰撞前进行。

### 3.3 从格平均应力求完整二阶导数

在上述模型内，S 为仿射函数。格平均 $\overline S$ 恰等于流体质心处 $S(X)$。可先计算每个源格的 $-3\overline{\Pi}^{neq}/(\rho_0\tau)$，再从相邻流体质心拟合 S 的仿射系数。三维中设计矩阵 $[1,X-B]$ 必须秩为 4，四个非共面质心是无噪声时的充分支撑，实际应检查条件数。

$$
\boxed{\displaystyle
 g=P S(B)n,\qquad
 H_{i,jk}=\tfrac12\big(\partial_k S_{ij}+\partial_j S_{ik}-\partial_i S_{jk}\big) .}
$$

第二式来自混合偏导交换。配合 $U(B)=u_b(B)$ 和 $\nabla U(B)=[\Omega]_\times+gn^T$ 就能重建二次场。压力梯度可从密度拟合后与 $(\tau-1/2)\Delta U$ 独立比较。存在不相容时应报告残差，不能强制覆盖测量值再宣布闭合。

**单个法向采样的限制。** 在局部坐标 $n=e_z$ 下，给 U 加上 $\varepsilon z(x,-y,0)$。该增量无散、调和，在 B 的一阶导数为零，在球面局部只有三阶及更高阶残差。它不改变 B 的壁速和 g，却使 $c=(1,0,1)$ 的 $\chi_c$ 改变 $2\varepsilon$。再考虑 $\varepsilon z(-y,x,0)$，其在整条法线上的速度和对称梯度均为零，离轴时仍改变半程点速度。增加同一法线上的采样数也不能替代切向邻域信息。

## 4. 逐事件散射公式

### 4.1 必须使用整步内的实际时刻

设整步内时刻为 $\theta$，子步 $l=0,\ldots,N-1$ 的半程接触时刻为 $\theta=(l+1/2)/N$。取当前入射方向 c，定义

$$
G_c(x,\theta)=F_c^*(x-\theta c)
=E_c(x)-a_\theta DE_c(x)+b_\theta D^2 E_c(x),
$$

$$
a_\theta=\tau-1+\theta,\qquad
b_\theta=\tfrac12\left[a_\theta^2+\tau(\tau-1)\right].
$$

沿直达段 G 恒定，且 $G_c(x,0)=F_c^*(x)$、$G_c(x,1)=F_c(x)$。令 h 为实际半程求积点。反向后要落在同一制造解的另一方向上，所需归一化增量为

$$
\boxed{\displaystyle
\Delta F_{c\to-c}(h,\theta)=G_{-c}(h,\theta)-G_c(h,\theta)
=-6c\cdot U(h)+2a_\theta c\cdot\nabla\pi-6b_\theta\chi_c .}
$$

真实质量增量为 $\rho_0 w_c V\Delta F$。对当前路径逐次更新质量并反向。任意接触序列由直达段不变性和接触跳变逐段相消，最后给出目标位置 d 上的 $F_{\sigma c}(d)$。若 $H=0$、$\nabla\pi=0$，恰好退回 [A02-7](AFFINE.md) 的仿射公式。U 是制造场在 h 处的延拓，物理壁速始终为刚体速度。

[现有追踪](../../Source/Preprocess/EbTransport.cpp)记录的 offsets 是沿初始方向的**带符号位移**。记其为 $o_j$，从第 0 次接触开始，则 $l_0=o_0$，$l_{j+1}=l_j+1+|o_{j+1}-o_j|$。相邻两次反向即使在同一点也处于不同时刻，不能用位移代替时间。事件顺序对前缀正性和载荷仍有意义。

### 4.2 单个方向无关的壁速不能表示全部修正

对旋转球 Stokes 二次场，

$$
\chi_c=\frac{15(c\cdot n)^2-3|c|^2}{R^2}\,c\cdot U_B .
$$

选 $R=3$、$B-C=(0,0,-3)$、$\Omega=(0,-10^{-3},0)$、$\tau=0.8$、$\theta=1/2$。在 h=B，$c=(1,0,1)$ 的 $b_\theta=-0.035$、$\chi_c=0.003$。平面项为 $-0.018$，额外项为 $+0.00063$，所需增量为 $-0.01737$。同一位置上，沿 $e_x$ 和 $e_z$ 算出的增量之和为 $-0.01821$。任何方向无关的等效速度 V 都应满足 $(e_x+e_z)\cdot V=e_x\cdot V+e_z\cdot V$，因此无法同时满足三个方向。这是方向函数的代数反例，未假设该点恰好具有这三条 EB2 反射路径。

## 5. 从点值到 EB2 体积平均

在源格或目标格内，以对应标签求积体积加权平均，记 $\xi=x-X$、$\Sigma=\langle\xi\xi^T\rangle$，X 为流体质心。对任一二次场有

$$
\overline U=U(X)+\tfrac12 H:\Sigma,\qquad
\overline F_c=F_c(X)+\tfrac32 c\cdot(H:\Sigma).
$$

碰撞后的二次项相同，因为 $DE_c$ 至多一次。若按测得的格平均值 $\overline F_c^*$ 重构出发分布，保持每个源格、每个方向的总质量可用

$$
F_c^{*,rec}(X+\xi)=\overline F_c^*
+\nabla F_c^*(X)\cdot\xi+
\tfrac32 c\cdot\big[H:(\xi\xi^T-\Sigma)\big].
$$

其中 $\nabla F_c^*=\nabla\pi+3(\nabla U)^Tc-3(\tau-1)\nabla(c^T\nabla U\,c)$，最后一项由 H 给出。两项增量的完整出发平均都为零。直接把格平均当成质心点值会漏掉 $\Sigma$ 项，尤其是各向异性的切格。

在 $X=B+\ell n$ 的特殊位置，格平均相对速度还有

$$
P\overline w=\left(\ell-\frac{\operatorname{tr}(P\Sigma)}{2R}\right)g+
 M P\Sigma n+\tfrac12(\ell^2+n^T\Sigma n)Pb
$$

对二次模型严格成立。这也说明第 2.2 节点值公式不能直接用于格平均。格平均应力拟合之所以可行，是因为应力在这个模型内只到仿射阶。

**需要哪一级几何矩。** 按单条压缩路线积分最终 $F_v(d)$，通常要有到达二阶矩。对一般源端重构也要有出发二阶矩。整个目标格若来自同一制造多项式，可按全标签双射直接算总平均，但这不会给出各路线的独立质量。角冲量若直接积分位置乘二次分布，最高涉及三阶几何矩。

[当前结构](../../Source/Case/EbTransportData.H)的路线有出发、到达和首次接触的体积与一次矩，另有按方向聚合的奇次反射出发二阶矩。它们不能一般性地恢复上述逐路线信息。下一阶段宜先用原始 EB2 标签验算，再判断能否按矩压缩。标签求积二阶矩是这里的离散真值，不等于精确球体切格的物理二阶矩。两种误差必须分开。

## 6. 空间变化的共享通量

### 6.1 同一二次场的精确收支

固定角点标签，记细格索引 i、角点位置 $z=\delta(i+a)$、下一细格 $j=i+c$、半程点 $h=z+\delta c/2$。沿用 [A02-4](FLUX.md) 的角点容量 $F_i^a$、双向通过容量 $P_{ij}^a$ 和反射容量 $B_{ic}^a=F_i^a-P_{ij}^a$。此处容量与归一化分布 $F_c$ 是不同量。对每个子步分别定义带格子权重的参考出流

$$
 A_c(z,\theta)=-\rho_0w_c\Delta F_{c\to-c}(h,\theta).
$$

保持以下两式就能闭合局部质量，

$$
 A_{-c}(z+\delta c,\theta)=-A_c(z,\theta),\qquad
 \sum_c A_c(z,\theta)=0 .
$$

第一式要求两端使用相同半程点、时刻和场。第二式对固定无散二次场成立。把 $U(z+\delta c/2)$ 展开，常量和二次项的方向奇次和为零，一次项给出 $\rho_0\delta\nabla\cdot U=0$，压力梯度与 $\chi_c$ 项分别按反向抵消。因此每一子步

$$
 R_{i,l}=-\delta^3\sum_{a,c} B_{ic}^a A_c(z,\theta_l)
 =\sum_j J_{ij,l},\qquad
 J_{ij,l}=\delta^3\sum_a P_{ij}^a A_c(z,\theta_l)=-J_{ji,l}.
$$

这要求标签完整、每次反射都用上述增量。对控制体 K，逐段实际净出流为 G 时，$\Delta M_K+G_K=\sum_l J_{\partial K,l}$。J 是参考场构造的量。存在时刻依赖时须按 l 加总，不得直接以一个子步的值乘 N。若轨迹混合后改道，需重新定义实际 G 和事件归属。

### 6.2 为什么简单平均两端梯度不够

两端对同一方向取平均可以实现第一式，却没有约束从同一 z 发出的全部方向。即使使用一个连续无散场也可能失败。取 $v=(x^5,-5x^4 y,0)$，在 z=0 代入线性速度项，

$$
 6\sum_c w_c\,c\cdot v(\delta c/2)
 =6(\delta/2)^5(1/3-5/9)=-\delta^5/24 .
$$

因此需要独立检查每个完整方向集合的离散散度。相邻源格各自拟合的局部多项式，不能凭单格拟合残差小就认定链路兼容。

### 6.3 一种满足两条恒等式的构造

下面是共享参考通量的存在性构造，也是后续试验的对照。先分离方向线性部分和其余奇部。无散时 $\sum w_c c\chi_c=\Delta U/9$，故

$$
 L_c=\chi_c-\tfrac13 c\cdot\Delta U,\qquad
 V_\theta=U-\tfrac{a_\theta}{3}\nabla\pi+\tfrac{b_\theta}{3}\Delta U,
 \qquad
 A_c=6\rho_0w_c[c\cdot V_\theta(h)+b_\theta L_c].
$$

这里 $L_{-c}=-L_c$ 且 $\sum w_c c L_c=0$。对同一二次制造场，$L_c$ 与空间无关，$V_\theta$ 无散。

**线性部分用共享向量势。** 定义中心差分算子

$$
 \mathcal D_\delta\phi(x)=
 \frac{6}{\delta}\sum_p w_p\,p\,\phi(x+\delta p/2),\qquad
 V_{\theta,\delta}=\mathcal D_\delta\times\Psi_\theta .
$$

固定时刻，各方向平移相互可交换，故 $\mathcal D_\delta\cdot(\mathcal D_\delta\times\Psi_\theta)=0$。在半程点用 $V_{\theta,\delta}$，完整方向和严格为零。这里必须先在完整格上定义共享势，包括所需的固体侧延拓，不能在求旋度前乘 EB2 开口。

对无散二次多项式，分解为各齐次项 $V_k$，令 $\Psi=\sum_{k=0}^2 V_k(x)\times x/(k+2)$，有 $\nabla\times\Psi=V_\theta$。D3Q19 四阶各向同性给出三次多项式上 $\mathcal D_\delta=\nabla+\delta^2\nabla\Delta/24$，所以改取 $\Psi_\theta=\Psi-\delta^2\Delta\Psi/24$ 能精确再现 $V_\theta$。一般曲面上如何从有噪声的局部数据得到同一向量势，还没有确定。

**剩余奇部用三边循环。** D3Q19 的九对非零方向中有三对轴向、六对面对角。给每对面对角选一个固定正向 $d=d_1+d_2$，其中 $d_1,d_2$ 是带符号的单位轴向。给边 $z\to z+\delta d$ 赋共享值 $K_d$，把同样大小的量各分一半，沿经过 $z+\delta d_1$ 和 $z+\delta d_2$ 的两条折线路径反向送回。每条边反向取负。每个三边循环在每个顶点净和为零，任意空间变化的循环强度叠加后仍然成立。

在空间常量情形，选 $K_d=6\rho_0w_d b_\theta L_d$。轴向 $e_i$ 上生成的值为 $-\sum_d d_i K_d$，由零一阶矩恰等于原轴向奇部。变系数时，生成的轴向值一般会偏离独立拟合值，必须度量偏差。循环构造的是参考通量系数，未引入真实跨格质量搬运，也没有证明其保持目标剪切、正性或角冲量。

**与 A02-6 的关系。** 原始正性研究表明首步样本没有从邻格借质量的必要。这里用相邻点重构导数和共享参考系数，属于几何和状态信息依赖。是否需要扩大真实出射质量的交换范围，仍应在新目标下重新判定。

## 7. 正性和力矩仍需要独立闭合

### 7.1 先检查每次接触前后的质量

对于只反向、不分路的制造路径，严格正性要求

$$
 F_c^{*,rec}(a)+\sum_{j=0}^{k-1}\Delta F_{c_j\to-c_j}(h_j,\theta_j)>0,\qquad
 k=0,\ldots,m .
$$

若以 $\lambda$ 同比缩放全部小扰动，路径前缀可写为 $1+\lambda d_k$。对两个旋向同时要求正性，允许的对称开区间满足 $|\lambda|\max_k|d_k|<1$，最大值应遍历全部路径和状态。这是制造解的幅度范围，不能当作生产限幅公式。

下一轮应拿新的出射方向和局部冲量要求重做 [A02-6 正性判别](FEASIBILITY.md)。常值加法核仍可能把任意小的正入射变为负值。新构造一旦混合通道、改变路径或共同限制多个前缀，就要将约束写在各事件的实际流入流出上，不能只验证末态。

### 7.2 源端重构增加一项角动量

关于同一球心，令 $p_{\rm in},p_{\rm out}$ 是路径出发与最终到达动量。每次反向的绝对壁面冲量为 $I_j=(m_j^-+m_j^+)c_j$，$T_a=\sum_j(h_j-C)\times I_j$。沿直段的位移与动量平行。令

$$
 E_{\rm dep}=\sum_r(a_r-X_s)\times p_{\rm in},\qquad
 E_{\rm arr}=\sum_r(d_r-X_t)\times p_{\rm out}.
$$

X 为对应源格及目标格流体质心，周期绕回项 W 与 [A02-5](STUDIES.md) 同号。完整域没有其他外力或边界输入时，

$$
 \boxed{ L^n_{\rm cell}-L^{n+1}_{\rm cell}-W
   =T_a+E_{\rm arr}-E_{\rm dep}. }
$$

常值重构时 $E_{\rm dep}=0$。现在即使每个出发方向总质量都保持不变，$E_{\rm dep}$ 仍可非零。例如纯刚体仿射速度、单格体积 V 的源端余项为 $\rho_0 V(\operatorname{tr}\Sigma\, I-\Sigma)\Omega$。同一稳态制造场且全标签完整时，源、目标两项可因同一点的动量相同而抵消，不能据此逐项删去。

若改用相对动量交换，单次另有 $(m^+-m^-)u_b$，其中 $u_b$ 是所选物理壁点处的刚体速度，不能把制造场延拓当成壁面速度。若把力矩作用点从 h 改成 B，还需核算 $(B-h)\times I_j$。质量无散本身不保证加权角冲量相同，原刚体轴矩等价证明不能直接用于新核。

## 8. 验证记录与研究顺序

[独立有理数测试](../../Tests/IBM/test_curved_shear.py)采用 Python 标准库，所有恒等式均逐项精确比较。新增 13 项，与原有 23 项合计 36 项。用 Python 3.10 或以上版本复现。

```sh
python3 -B -m unittest Benchmarks/RotatingSphere/test_conditions.py Tests/IBM/test_moving_wall.py Tests/IBM/test_affine_shear.py Tests/IBM/test_curved_shear.py
```

- 旋转球 Taylor 系数、解析牵引积分符号，定常调和场及非零压力梯度场的 BGK 质量、动量和直达恒等式。D3Q19 取轴向坐标和有理数旋转坐标两种表示。
- 用四个非共面质心上的两点求积平均应力恢复全部 Hessian 分量。另验算相同壁面剪切却有不同方向修正的反例，以及单条法线无法识别的变化。
- $\tau=0.8,1,1.3$，N=1/2/4/8，枚举各子步有无反射的全部组合，共 $3(2+4+16+256)=834$ 种接触序列。在给定小振幅、一个斜向的非零压力梯度制造场上，全部前缀为正，末值与目标分布严格一致。这些是代数序列，不表示实际 EB2 会出现全部组合。
- 检查共享二次场的反向反号和完整方向和、连续无散反例、离散旋度、三边循环、格平均与源端角动量余项。仅做代数检查，未运行新 EB2 几何、GPU 或物理力矩试验。

**下一轮按三步分离误差。** 先在真实 EB2 支撑上冻结同一个二次多项式，按原始标签验证出发与到达二阶矩、全部方向、实际接触时刻和两端角动量。随后只用格平均应力重构，检查邻域秩、条件数、曲率偏差和共享通量。最后用无界旋转球解析场作独立空间收敛对照，再进入有限振幅的正性与演化研究。二次制造解通过不能代替旋转球验收。
