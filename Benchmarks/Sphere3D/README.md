# Sphere3D 静态 Surfel 案例包

本目录只验证 P2-IBM 前处理。`case.kind=sphere_static` 在周期盒中心生成静止球体三角面，按网格块裁剪为 Surfel，并写出 V6 案例包。`sphere.radius` 必填，`sphere.subdivisions` 默认 3；它从八面体开始，每级把每个三角面分为四面。当前求解器会拒绝 V6，球体流动和载荷尚未验收。

在 GPU 工作站的验证构建中，执行：

```sh
python3 Benchmarks/Sphere3D/T20_surfel_package.py \
  /path/to/lbm3d_preprocess /path/to/lbm3d_surfel_package_contract \
  /tmp/lbm3d-surfel-package-test
```

脚本分别以 1、2、4 rank 生成 24³ 周期盒、半径 5 的临时球体包，再以 1、2、4 rank 读取每个包，比较网格块、流体格、方向记录、交叠记录和逐值哈希。球面跨越七个网格块；包含无 Surfel 的块，检查重新分区读取时不会漏掉空块。读取时按当前块到 rank 映射重建支撑格路由，并强制以交错映射验证多卡远程支撑。`T21_surfel_transport.py` 逐方向检查源格扫掠体积不超过流体体积、静止场逐格详细平衡；`T22_surfel_step.py` 用非均匀分布函数检查无碰撞单步的质量、流固冲量和固体格写入。另检查半径 4.7、二级剖分球面。测试只覆盖静态凸球几何、CPU 输运账本与 I/O；非凸体积、多面首次碰壁、数值壁面与球体 Re=100／250／300 验收仍按[实施计划](../../LBM3D实施任务.md)推进。
