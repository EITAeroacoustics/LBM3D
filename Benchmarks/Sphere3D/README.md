# Sphere3D 静态 Surfel 案例包

本目录验证 P2-IBM 前处理和单层一阶 Surfel 试算。`case.kind=sphere_static` 在域中心生成静止球体三角面，按网格块裁剪为 Surfel。`sphere.radius` 必填，`sphere.subdivisions` 默认 3；`sphere.center_x/y/z` 可指定球心的物理坐标，未指定的轴取计算域中心；它从八面体开始，每级把每个三角面分为四面。可选 `sphere.ux/uy/uz` 设置初始均匀速度（默认 0）。全周期时写 V6 案例包；`sphere.inlet_outlet=1` 时设置 x-low 远场速度特征入口、x-high 固定密度出口及 y/z 周期，默认写 V7 包；指定正的 `sphere.sponge_width_cells` 后写 V8 包。`sphere.outlet_density` 默认 1。球体流动／载荷仍未通过物理验收。

在 GPU 工作站的验证构建中，执行：

```sh
python3 Benchmarks/Sphere3D/T20_surfel_package.py \
  /path/to/lbm3d_preprocess /path/to/lbm3d_surfel_package_contract \
  /tmp/lbm3d-surfel-package-test
```

脚本分别以 1、2、4 rank 生成 24³ 周期盒、半径 5 的临时球体包，再以 1、2、4 rank 读取每个包，比较网格块、流体格、方向记录、交叠记录和逐值哈希。球面跨越七个网格块；包含无 Surfel 的块，检查重新分区读取时不会漏掉空块。读取时按当前块到 rank 映射重建支撑格路由，并强制以交错映射验证多卡远程支撑。`T21_surfel_transport.py` 逐方向检查源格扫掠体积不超过流体体积、静止场逐格详细平衡；`T22_surfel_step.py` 用非均匀分布函数检查无碰撞单步的质量、流固冲量和固体格写入。另检查半径 4.7、二级剖分球面。测试只覆盖静态凸球几何、CPU 输运账本与 I/O；非凸体积、多面首次碰壁、数值壁面与球体 Re=100／250／300 验收仍按[实施计划](../../LBM3D实施任务.md)推进。

`T23_surfel_aa_bits.py` 用初速 0.02 的 24³ 周期球体检查第 0／1／2／10 步的 1／2／4 卡整场 19 分量逐字节一致、体积加权质量相对初值漂移不超过 `1e-8`，并用案例包体积账本逐格逐方向核对第 1 步物理分布函数（最大绝对误差不超过 `1e-8`）。它还以 `ibm.load_interval=1` 检查流体作用在球体上的流向力为正、横向力和力矩接近零、1／2／4 卡载荷一致：

```sh
python3 Benchmarks/Sphere3D/T23_surfel_aa_bits.py \
  /path/to/lbm3d_preprocess /path/to/lbm3d /tmp/lbm3d-surfel-aa-test
```

这是固定无滑移一阶路径的并行正确性门槛，不代替 Re=100／250／300 的入口／出口、尾流和载荷物理验收。

`T24_open_boundary.py` 另用 V8 均匀流检查 0／1／2／10 步、入口／出口球体检查 0／1／2／10／50 步的 1／2／4 卡整场逐字节一致。均匀流包含非零横向速度，用解析平衡态检查边界重构；球体检查入口特征关系 `u_x+c_s(ρ/ρ₀−1)=u_∞` 与出口密度。另在奇步通过物理场接口读取入口、出口截面，覆盖 AA ghost 中的入射分布函数。GPU 工作站 29 次运行全部通过：整场 19 分量跨 rank 逐字节一致，均匀场最大绝对误差 `1.81e-10`，球体边界特征关系和出口密度最大残差 `5.11e-10`。测试证据见 [V8 缓冲层短程记录](open_boundary_sponge_evidence_20261203.json)，工作站临时目录为 `/tmp/lbm3d-t24-sponge-v8-release-20261203`：

```sh
python3 Benchmarks/Sphere3D/T24_open_boundary.py \
  /path/to/lbm3d_preprocess /path/to/lbm3d /tmp/lbm3d-open-boundary-test
```

出口横向速度当前取给定入口横向速度；球体验收工况取零。可用 `sphere.sponge_width_cells` 明确两端二次缓冲层的宽度，默认 0（无缓冲层）；正宽度写入 V8 案例包。层内 BGK 后的分布函数按最大强度 0.15 逐渐松弛到给定远场平衡态；远离两端的常规碰撞核不做这项修正。正式球体试验需在输入中指定足以覆盖出射扰动、但不触及球面和近尾流的宽度，并在网格加密时保持相同物理宽度。该缓冲层是抑制边界反射的候选数值处理，并非 Surfel 体积力，不能单凭稳定运行放行球体物理结果。

`T25_sphere_diagnostics.py` 对**完成**的运行日志计算球径对流时间 `t*=t U∞/D`、阻力系数 `C_D=F_x/[0.5 ρ∞ U∞² πD²/4]`、选定后期窗口的均值／波动／前后半窗差。传入单个中心 `y` 截面时，脚本从球后中心线的首个负到非负流向速度过零点计算回流长度 `L/D`；没有过零点则返回 `null`。脚本拒绝不完整或指标中出现非物理值的运行。示例：

```sh
python3 Benchmarks/Sphere3D/T25_sphere_diagnostics.py /path/to/solver.log \
  --diameter 12 --speed 0.1 --start-tstar 10 \
  --center-x 64 --center-z 32 --plane /path/to/center-y.csv
```

`T26_sphere_run.py` 将前处理、1／2／4 卡求解和上述诊断固定为可复核的一次运行。输入明确指定网格、球径、球心、Re、速度、缓冲宽度与后期统计起点；脚本保留输入、日志、中心截面和带二进制／输入哈希的 `result.json`，完成后删除临时四分量宏观初态包。运行示例：

```sh
python3 Benchmarks/Sphere3D/T26_sphere_run.py \
  /path/to/lbm3d_preprocess /path/to/lbm3d /tmp/sphere-re100-d8 \
  --cells 256 128 128 --diameter 8 --center 64 64 64 \
  --speed 0.1 --reynolds 100 --steps 2400 --start-tstar 20 \
  --ranks 4 --sponge-width-cells 16
```

Re=100 的物理对照优先使用 [Kim–Kim–Choi 的球体阻力数据](https://electronicsandbooks.com/edt/manual/Magazine/J/Journal%20of%20Computational%20Physics/Volume%20171/1/6.pdf)（`C_D≈1.087`）及 [MFIX-Exa 的球体基准](https://mfix.netl.doe.gov/doc/mfix-exa/guide/latest/tutorials/fluid/steady-flow-around-sphere.html)（回流长度约 `0.88–0.89D`）。后者采用上游 8D、下游 16D、横向半宽 8D 的大计算域并做网格研究。当前小域试算仅用于边界稳定性筛选；正式物理验收须核查上下游位置、横向周期镜像、缓冲层位置、球面剖分和网格收敛。Re=250／300 还须检查非轴对称稳态或周期脱涡及对应载荷频率。

[Re=100、D=8 宽域试算记录](re100_d8_wide_pilot_20261203.json)使用 `256×128×128`、上游到球心 8D、横向宽 16D、缓冲层 2D、4 卡运行到 `t*=30`。`t*=20–30` 的平均 `C_D=1.3942`，回流长度 `1.173D`；相对上述参考分别高约 28% 和 33%。这表明仅增加计算域不能使当前一阶 Surfel 路径达到物理验收，下一步需比较壁面散射改进与网格细化。
