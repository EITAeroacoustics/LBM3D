# Sphere3D 静态 Surfel 案例包

本目录验证 P2-IBM 前处理和单层一阶 Surfel 试算。`case.kind=sphere_static` 在域中心生成静止球体三角面，按网格块裁剪为 Surfel。`sphere.radius` 必填，`sphere.subdivisions` 默认 3；`sphere.center_x/y/z` 可指定球心的物理坐标，未指定的轴取计算域中心；它从八面体开始，每级把每个三角面分为四面。可选 `sphere.ux/uy/uz` 设置初始均匀速度（默认 0）。全周期时写 V6 案例包；`sphere.inlet_outlet=1` 时设置 x-low 远场速度特征入口、x-high 固定密度出口及 y/z 周期，并写 V7 包。`sphere.outlet_density` 默认 1。球体流动／载荷仍未通过物理验收。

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

`T24_open_boundary.py` 另用 V7 均匀流检查 0／1／2／10 步、入口／出口球体检查 0／1／2／10／50 步的 1／2／4 卡整场逐字节一致。均匀流包含非零横向速度，用解析平衡态检查边界重构；球体检查入口特征关系 `u_x+c_s(ρ/ρ₀−1)=u_∞` 与出口密度。另在奇步通过物理场接口读取入口、出口截面，覆盖 AA ghost 中的入射分布函数。GPU 工作站 29 次运行全部通过：整场 19 分量跨 rank 逐字节一致，均匀场最大绝对误差 `1.81e-10`，球体边界特征关系和出口密度最大残差 `4.58e-10`。测试目录为 `/tmp/lbm3d-t24-characteristic-20261203-a`：

```sh
python3 Benchmarks/Sphere3D/T24_open_boundary.py \
  /path/to/lbm3d_preprocess /path/to/lbm3d /tmp/lbm3d-open-boundary-test
```

出口横向速度当前取给定入口横向速度；球体验收工况取零。Re=100、球径 12 格的初步试算中，64³ 域的入口距离约 2.2D，固定速度入口约 200 步失稳，改用特征入口仍约 320 步失稳；128×64×64 域的入口距离约 4.8D，特征入口已运行 400 步且分布函数保持正值。后者仅约 1.7 个球径对流时间，阻力未收敛。仍须检查入口／出口与横向周期镜像的域尺寸敏感性、回流和长程稳定性，才可作 Re=100／250／300 物理结论。
