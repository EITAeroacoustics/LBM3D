# Sphere3D 开发案例

`SphereCase.H` 与 `PreprocessCase.cpp` 提供球体初始宏观场，并声明必须提供 `surface.stl_file`；前处理入口统一读取无量纲物理坐标下的标准二进制 STL，并在 V24 稀疏加密包中生成静态 Surfel 与反射目标计划。分层球体的运行、位级检查和物理验收见 [RefinedSphere3D](../RefinedSphere3D/README.md)。

[代码回归与定版审查](../../Tools/regression_selection.md#球体规模)优先小球或 D48，最大 D96。规模复核共用 [T72 和 T76 的五层布局](../RefinedSphere3D/generate_d96_box_wake.py)。前处理使用 MPI-IO 分片读取二进制 STL，只保留本地网格需要的面片与支撑平面。[T56 外层加密记录](../RefinedSphere3D/RECTANGULAR_GRID.md)仅供历史追溯。

`T24_open_boundary.py` 在六面缓冲厚度均显式设为 0 的条件下，验证单层均匀流的 x-low 速度入口、x-high 固定密度出口，以及 y/z 周期或成对开放远场边界。它检查 0／1／2／10 步、1／2／3／4 rank 的整场一致性、奇步边界截面、奇偶步瞬态入口速度与出口密度，以及长步数混合边界稳定性。[现行边界回归记录](v15_velocity_density_open_boundary_20261210.json)保存本次验证；[旧记录](v15_no_sponge_open_boundary_20261210.json)仅供特征入口历史复现。该测试不包含 Surfel。历史单层球体 Surfel 测试与数据已随旧路线移除。

`T24_open_boundary.py` 同时覆盖 V9 的 y/z 开放远场均匀流，包含 x 与侧面交线的 AA 奇偶步、1／2／3／4 rank 短程整场一致性，以及低黏度单卡 200 步检查。另用 `96×24×24`、`u_x=0.1`、`ν=0.0048` 的混合边界均匀流，开发默认运行 960 步，正式定版传入 `--release` 直接运行 12000 步，检查 1／4 rank 整场逐位一致、密度、动能和最小分布函数。同一门槛还要求前处理拒绝没有独立内侧格的 1／2 格 x 域；[边界网格块回归记录](../../Tests/Core/boundary_thin_blocks_20261210.json)保存本轮结果。`sphere.side_far_field=1` 配合 `geometry.is_periodic=0 0 0` 为分层小球生成 V15 包；侧面物理反射率及升阻力敏感性仍待验收。

[本轮 V9 GPU 均匀流记录](v9_side_far_field_lowvisc_gpu_20261209.json)保存 0／1／2／10 步、1／2／3／4 rank 的整场哈希，以及低黏度 200 步检查。

[T24 同步源码复测记录](t24_open_boundary_exact_source_20261210.json)包含 37 组运行和 1／4 rank 的 12000 步混合边界检查。

`T62_sparse_sponge.py` 使用均匀流对照无缓冲包与 x-min、y-min 两个贴边缓冲区的 V24 稀疏包，检查默认最大强度 0.15、仅存储受影响格点、首步缓冲区内有效且区外逐字节不变，以及 1／2／4 rank 前处理写包结果一致。它还检查六个面同时启用时的稀疏体积，并对两面、六面配置分别执行 0／1／2／10 步 × 1／2／4 卡整场逐字节一致性测试；额外用 x-min 单面案例检查四卡中三卡有流体块、无本地海绵块时，0／1／2／10 步仍与单卡逐字节一致。这些是数值结构门槛，不代表球体反射率或载荷验收。

[无本地海绵块回归记录](v17_sparse_empty_rank_20261210.json)保存扩展后 36 组运行的整场哈希，包含原有两面和六面测试，以及新增单面测试。

[V17 单层 GPU 检查记录](v17_face_sponge_gpu_20261209.json)包含 16 组运行；两面与六面配置分别保存 5,120 和 7,552 个 L0 受影响格点。

[V17 完整 T62 复测记录](v17_face_sponge_core_audit_20261210.json)使用已同步本地 C++ 源文件的工作站副本，包含 27 组运行，其中两面与六面配置各有 12 组整场测试；结果均通过。

[海绵层 Guo 力短程对照](v17_sponge_guo_perf_20261210.json)是路线确定前的历史性能记录。当前固定为正强度海绵格点跳过 Guo 力；后续回归检查逐格互斥，不再重复两种实现的性能对照。

2026-12-10 生产构建复核使用源码提交 `93f0310`、AMReX 26.11 和 V100 `sm_70`，设置 Release `-O3 -DNDEBUG`、`LBM_DISTRIBUTION_FP32=ON`、`LBM_ENABLE_TEST_HOOKS=OFF`。安装包外部案例的 5 项测试全部通过；生产程序读取 T62 生成的 V17 六面包（7,552 个受影响格点），完成一步推进。该检查覆盖发布配置的构建、链接和短程启动，不代表声学反射率或球体载荷验收。

`T64_sponge_wave_sensitivity.py` 调用 GPU 验证目标 `lbm3d_equilibrium_sponge_response`，测量正入射声脉冲在 8／12／16 格缓冲厚度、2／4 格脉冲宽度和 `u_x=0／0.05` 背景流下的返回特征量；最大强度依次为 0／0.15／0.3。全部工况执行原有逐级十倍反射降低断言，并检查稀疏强度场与全域零填充强度场的 AA 存储逐位一致；默认工况和 16 格、2 格脉冲、`u_x=0.05` 另做 1／2／4 rank 检查。运行方法：

```sh
python3 Benchmarks/Sphere3D/T64_sponge_wave_sensitivity.py \
  /path/to/lbm3d_equilibrium_sponge_response \
  Tests/Core/inputs_equilibrium_sponge_response /path/to/new-run
```

[零强度分流前后对照](v17_zero_strength_dispatch_20261210.json)记录提交 `72d18c5` 的回归：T62 的 27 组有效区分布函数字节流 SHA256 与修复前逐项相同，T65 的 11 组斜入射打印指标逐项相同，T64 的 16 组稀疏／全域系数场逐位对照均通过；该记录不评价性能或其他物理工况。

脚本调用 `T63_sponge_reflection_spectrum.py`，仅对入射谱达到峰值 1% 的频点报告返回／入射比；有背景流时分别用 `c_s+u_x`、`c_s-u_x` 标注入射和返回波长。这是连续介质声速给出的名义波长，短波段仍可能有 LBM 离散色散。[本轮频率与参数扫描记录](v17_sponge_wave_sensitivity_20261210.json)包含 16 组运行。以零背景流、2 格脉冲、强度 0.15 为例，8／12／16 格厚度的峰值返回比为 0.0463／0.0126／0.00334。此有限时间窗、正入射平面波测试不涵盖斜入射、六面角部声波或球体后期载荷，仍是诊断记录。

`lbm3d_oblique_sponge_response Tests/Core/inputs_oblique_sponge_response` 检查 45° 小幅声波包经过 x-high 稀疏海绵层后的返回信号。测试用 y 向第 2 傅里叶模态和 x 向线性声学特征量，在 x=40 采样；从加倍长度的周期 x 域参考解中扣除波包本身的左行分量，再取 50～160 步内的返回峰值。这样同时计入海绵内缘的早期返回和出口的晚期返回。以 `mpirun -np 1/2/4` 运行；可用 `test.sponge_width_cells=8/12/16` 与 `test.sponge_maximum=0.15/0.3/0.5` 扫描厚度和最大强度。[斜入射记录](v17_oblique_sponge_response_20261210.json)包含 9 组单卡参数组合和 16 格、强度 0.3 的 2／4 卡对照。无海绵的归一化返回峰值为 0.473；强度 0.3 时，8／12／16 格分别为 0.106／0.111／0.123；16 格时，强度 0.15／0.3／0.5 分别为 0.0992／0.123／0.135。1／2／4 rank 的结果在打印精度内一致。较厚或较强的缓冲并不保证更小的返回峰值；第 160 步仍有非零返回信号。该工况只覆盖一个横向模态和有限时间窗，不能代表频率分辨反射率、多角度或球体物理验收。

[返回窗口 L2 诊断记录](v17_oblique_sponge_window_l2_20261210.json)在同一探针上增加 `window_l2_ratio = sqrt(sum(a_sponge²) / sum(a_open²))`，求和范围为 50～160 步；原有峰值和步数均未改变。测试现在同时要求返回峰值降低至少一半、窗口 L2 幅值低于无缓冲工况。16 格厚度下，最大强度 0.15／0.3／0.5 的窗口比值分别为 0.255／0.303／0.328，说明较强缓冲在此工况中也会增大整个窗口的返回幅值。所有扫描配置的窗口比值仍小于 1。该测试所设强度 0.5 尚需按目标声波频率、入射角与计算域校准；此单探针指标不等于频率反射率或球体载荷验收。

当前 T65 又加入 y 向第 0、1 傅里叶模态，名义入射角分别为 0°、约 26.6°，与原 45° 模态同用 16 格、最大强度 0.3 的配置做 1／2／4 rank 对照。[三方向记录](v17_oblique_multiangle_20261210.json)共 17 组运行，三种角度的返回峰值与窗口 L2 均小于未加海绵的开边界，打印指标跨 rank 一致；原 45° 的 11 组指标与上一轮记录逐项相同。26.6° 与 45° 在第 160 步仍有返回信号；三种名义角度和有限时间窗不构成全角度或频率分辨反射率验收。

使用 `T65_oblique_sponge_sensitivity.py` 复现当前扫描和报告：

```sh
python3 Benchmarks/Sphere3D/T65_oblique_sponge_sensitivity.py \
  /path/to/lbm3d_oblique_sponge_response \
  Tests/Core/inputs_oblique_sponge_response /path/to/new-run
```

`T66_oblique_sponge_spectrum.py` 在三种名义角度下开启逐步模态采样，并在 45° 时增加 x=36／44 两个探针，将诊断延长到 220 步，并对入射与返回信号分别作 Hann 窗傅里叶变换。它只比较同一频率下海绵／无海绵返回谱幅值；入射谱不足峰值 1% 或无海绵返回谱不足峰值 5% 的频点不报告比值。[有限窗频谱记录](v17_oblique_probe_sensitivity_20261210.json)显示，45° 在频率约 0.0136／步处、x=36／40／44 的比值分别为 0.989／0.959／0.920，而约 0.0317／步处分别为 0.060／0.049／0.043；峰值改善不能代表所有频率同等改善。入射与返回窗口长度不同，220 步末仍可能有返回信号，因此这些比值不是校准后的反射系数，也不构成宽频物理验收。复现命令：

```sh
python3 Benchmarks/Sphere3D/T66_oblique_sponge_spectrum.py \
  /path/to/lbm3d_oblique_sponge_response \
  Tests/Core/inputs_oblique_sponge_response /path/to/new-spectrum-run
```

T66 现记录 `open_return_tail_fraction_of_peak` 和 `sponge_return_tail_fraction_of_peak`，即返回时间窗末点幅值与该窗口最大幅值之比。[重跑记录](v17_oblique_window_tail_20261210.json)中，45° 的 x=36／40／44 探针在末点仍有海绵返回峰值的 0.597／0.476／0.324；原有频谱数值逐项相同。当前时间窗截断了返回波，解释低频频谱比值前需延长观测。历史频谱记录生成于加入此字段之前。

[参照域与观测窗复核](v17_oblique_reference_window_20261210.json)将 T66 周期参照域沿 x 从 128 格扩至 384 格，并增加可选 `--last-step 440`；默认 T65 的 160 步参照域与 17 组数值保持不变。原 128 格参照波在 220 步内可能绕回：0° 海绵返回信号的末点／峰值比从 0.191 降至 0.001。45° 延长至 440 步后，x=36／40／44 的末点比仍为 0.426／0.306／0.169。不同长度的 Hann 窗频谱比值不能直接比较；低频反射率仍需独立的长窗测量。

[880 步长窗诊断](v17_oblique_long_window_20261210.json)使用 1024 格周期参照域。T66 同时记录最后 50 步内的返回峰值与整个返回窗峰值之比，避免单个末点恰好落在振荡波谷。约 26.6° 工况的海绵尾窗峰值比为 0.506；45° 的 x=36／40／44 探针分别为 0.338／0.332／0.333，明显高于对应末点比 0.189／0.100／0.049。返回信号仍未结束，当前频谱比值不能视为单次反射系数或宽频吸收验收。

`lbm3d_far_field_response Tests/Core/inputs_far_field_response` 还检查 y-high 稀疏 Type II 缓冲与 y 向开放远场组合。该直接核心测试使用 x/z 周期、y 双侧开放，正入射声波在 y=40 的 80～110 步返回峰值须比无缓冲远场至少低十倍；负强度场仍须在初始化时拒绝。用 `mpirun -np 1/2/4` 分别运行。[y 侧面响应记录](v17_y_face_sponge_response_20261210.json)中无缓冲与缓冲峰值分别为 `2.21348e-4`、`2.56757e-6`，1／2／4 rank 的打印值一致。这项测试覆盖侧面吸收项，不代表六面角部或斜入射的物理验收。

`lbm3d_multiface_sponge_response` 有三个输入：`Tests/Core/inputs_edge_sponge_response` 使用 x 周期、y/z 开放网格，在 y-high/z-high 交线附近施加两个重叠缓冲层；`Tests/Core/inputs_corner_sponge_response` 使用六面开放的 64³ 网格，在 x-high/y-high/z-high 三面交点附近施加三个缓冲层；`Tests/Core/inputs_six_face_sponge_response` 在同一网格开启全部六面。初始速度分别沿 y/z 平面 45° 或三维体对角线，高斯小扰动在 max 面重叠区探针的峰值须至少衰减五倍，后期内侧探针响应须至少降低三倍；六面工况另要求 min 面重叠区的早期峰值降低五倍。三个输入均用 `mpirun -np 1/2/4` 运行；[交线](v17_edge_sponge_response_20261210.json)、[三面交点](v17_corner_sponge_response_20261210.json)与[六面](v17_six_face_sponge_response_20261210.json)记录保存各自结果。这些测试只验证有限时间窗内的局部波幅，未给出频率反射率或球体载荷结论。

[V16 单层 GPU 历史检查记录](v16_sparse_sponge_gpu_20261209.json)保存旧矩形区与全局封顶规则的二进制哈希与逐步整场哈希。
