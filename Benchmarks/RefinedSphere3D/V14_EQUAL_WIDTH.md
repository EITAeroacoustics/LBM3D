# V13/V14 等宽逐位门槛

用同一份已审核的稀疏球壳布局和同一个前处理程序，分别生成两个案例包。V13 输入仅保留 `sphere.sponge_width_cells = 12`；V14 输入另加 `sphere.outlet_sponge_width_cells = 12`。两个输入的 `package.path` 必须不同，其余物理参数、分块和 MPI rank 数相同，且都设置 `package.reflected_transport = 1`。显式的新键使等宽案例写出 V14；旧 V13 的单宽度在读取时映射为入口、出口各 12 格。

在 GPU 工作站上以相同 rank 数分别前处理，然后使用同一个 `lbm3d_refined_surfel_contract` 二进制，对两个包分别运行 T34 的完整矩阵；`--reviewed-layout` 指向各自输入使用的同一布局：

```sh
LBM_GPU_MAP=0,1,2,3 mpirun -np 4 python3 Benchmarks/TGV3D/rank_gpu.py \
  /path/to/lbm3d_preprocess /path/to/v13/inputs
LBM_GPU_MAP=0,1,2,3 mpirun -np 4 python3 Benchmarks/TGV3D/rank_gpu.py \
  /path/to/lbm3d_preprocess /path/to/v14/inputs
python3 Benchmarks/RefinedSphere3D/T34_sparse_sphere_bits.py \
  /path/to/lbm3d_refined_surfel_contract /path/to/v13/inputs \
  /path/to/v13-t34 --reviewed-layout /path/to/layout.txt
python3 Benchmarks/RefinedSphere3D/T34_sparse_sphere_bits.py \
  /path/to/lbm3d_refined_surfel_contract /path/to/v14/inputs \
  /path/to/v14-t34 --reviewed-layout /path/to/layout.txt
python3 Benchmarks/RefinedSphere3D/T43_v13_v14_equal_bits.py \
  /path/to/v13-t34/result.json /path/to/v14-t34/result.json \
  /path/to/v13-v14-equal-report.json
```

T34 每个包执行 0／1／2／10 粗步 × 1／2／4 rank，读取各层有效区全部 19 个 AA 存储分量的 FIFO 字节流并记录哈希。T43 要求两个 T34 都通过且使用同一测试二进制，然后核对除版本和宽度编码外的包头、包内所有文件、12 组整场及逐层哈希、质量、每步 17 位输出载荷的跨版本和跨 rank 一致性，以及动量账本的跨版本一致性。报告 `status=passed` 才表示新旧等宽路线逐位相同；此门槛不代表 Re=250 物理验收。将 V14 出口宽度改小后，再单独运行 T34 验证跨 rank 一致性，不应与等宽基线做逐位相等检查。

GPU 短程试验可用固定 32³ 小球输入：四层 `refinement.layout_file` 的盒分别为 L0 `(0,0,0)–(31,31,31)`、L1 `(16,16,16)–(47,47,47)`、L2 `(48,48,48)–(79,79,79)`、L3 `(112,112,112)–(143,143,143)`；物理域 `32³`、球心 `(16,16,16)`、半径 `0.75`、`sphere.subdivisions=2`、`sphere.ux=0.02`、两端缓冲层各 2 个 L0 格。此时给两次 T34 命令均加 `--small-sphere` 和指向该布局的 `--reviewed-layout`，仍由 T43 做相同的 12 组结果对照。小球模式的流体体积基准 `32766.389395316633` 来自此前同几何的 V13 短程包；它只用于回归检查。

另外用整合后的 V14 CUDA/MPI 二进制读取已完成的 D96 五层 V13 包，重跑 T34 的 0／1／2／10 步 × 1／2／4 rank。12 组有效区 19 分量整场与逐层 SHA、流体质量、末次载荷及动量账本均与原 V13 冻结记录完全相同；证据见 [五层兼容性记录](v14_l4_v13_compatibility_20261204.json)。这项检查验证旧包读取与 AA 数据流，不能代替六级网格或 Re=250 的物理验收。
