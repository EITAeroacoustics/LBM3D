# AMReX 26.11 EB2 与前处理几何算法审阅

2026-12-12 · CPU MPI/OpenMP · 三维 DOUBLE · Release · 每 rank 两个线程

> 本文保留决策前的评估和实测数据。下文选型建议已由 [P2-IBM-EB2](../../LBM3D实施任务.md#p2-ibm-eb2) 取代，所列问题作为统一迁移的验收依据。

## 决策前的建议（已撤销）

建议优先使用 EB2 做小规模独立几何对照，读取格子类型、体积分数、质心和格面开口。生产 V13/V15/V17 暂时保留分片 STL、逐三角面裁剪和方向输运。下列三个问题分别阻断直接替换、单独用 EB2 排除候选格、以及将内置 STL 读取用于大规模生产。

## 1. 球体切格集合相同，体积和一阶矩却不兼容

对同一份二进制球面 STL，在相同的 `Geometry`、`BoxArray` 和 `DistributionMapping` 上，先用 `EB2::Build(geom,0,0)` 和 `EBSupport::full` 取数据，再走项目的 分片、校验与路由（历史文件 `SurfaceRouting.cpp`） 和 PreparedConvexSurface::BuildCells（历史文件 `SurfelFluidCells.cpp`）。球心 (1,1,1)，半径 0.75，八面体细分 5 次，共 8,192 面，64³ 域中直径 24 格。对照值取文件实际存储的 FP32 顶点围成的体积。

| 量 | 1 rank | 4 rank |
| --- | ---: | ---: |
| STL 有向积分 | 1.764545034537993 | 同左 |
| 项目凸体切格 | 1.764545034537989 | 1.764545034537992 |
| EB2 | 1.758410300156889 | 1.758410300156895 |
| 两种算法共同识别的切格 | 2,690 | 2,690 |
| 体积差超出目标行容差的格子 | 2,546 | 2,546 |
| 最大流体体积分数差 | 0.02619289 | 0.02619289 |
| 最大归一化一阶矩分量差 | 0.00480671 | 0.00480671 |

EB2 总固体积偏低约 0.348%。用 [TargetRowVolumeCloses](../../Source/Case/ReflectedTransportData.H) 把现有几何流体体积作为理想闭合的入射体积、EB2 流体体积作为替换后的目标体积，逐格检查兼容性。原探针在全域累计 `mismatch`，未限定切格交集。下文复测单独统计交集，确认默认参数下 2,546 个超差格均在交集内。该对照未实际生成或验证 EB2 反射行。一阶矩以单元中心为原点，除以格宽的四次方。EB2 的质心是相对格心的格宽单位偏移，转换为物理坐标后才可与项目质心比较。

AMReX 源码 `Src/EB/AMReX_EB_STL_utils.cpp:1277` 在不规则格边取截点，`AMReX_EB2_Level.H:619–653` 先构造格面再构造格子，`AMReX_EB2_3D_C.cpp:97–134` 由格面开口和面矩求单个法向、边界面积及体积分数。多个原始平面在格内相遇时，这些汇总量无法保留原面片分区。

### L 形误差定位

使用 [28 面 L 形 STL](../Preprocess/make_l_shape_stl.py)。解析体为两个不重叠长方体 [0,2]×[0,1]×[0,1] 与 [0,1]×[1,2]×[0,1] 的并，逐格求交得到参考体积及一阶矩。边长 4，三个轴下界均为 −1 + 0.5h，h = 4/N。

| N | EB2 固体积，解析值 3 | 切格数 | 最大单格体积分数误差 |
| ---: | ---: | ---: | ---: |
| 16 | 2.856246113 | 226 | 0.125 |
| 32 | 2.962499514 | 898 | 0.125 |
| 64 | 2.990429627 | 3,586 | 0.125 |
| 128 | 2.997583000 | 14,338 | 0.125 |

32³ 下 170 格的体积分数误差超过 1e-10。单平面格最大误差为 0，棱和顶点所在格的有符号体积差合计分别为 −0.03515625 和 −0.002344236。1/2/4 rank 的格数和最大误差一致，总量有末位归约差异。联合设置 `eb2.small_volfrac=0`、`eb2.stl_use_bvh=0` 未改变单 rank 的这一结果。将偏移改为 0.25h 或 0.75h，最大单格误差均达到 0.3515625。整体积随加密趋近解析值，局部误差仍会影响反射支撑。

## 2. 薄板漏检使 EB2 单独排除候选格不安全

闭合薄板 [−1/64,1/64]×[0,1]×[0,1]，体积 0.03125。在上述半格偏移网格上，两侧界面落在同一对 x 节点之间。32³ 和 64³ 分别有 81 和 289 个解析相交格，常规 EB2 均报告 0 切格、固体积 0，程序正常返回。该反例用于验证未解析特征必须拒绝。即使 `cover_multiple_cuts=false`，也不能据此保证发现同格多片流体。

26.11 的 `AMReX_EB2_Level_STL.cpp:13–26` 仅在同时启用多切请求和 `eb2.test_marching_cubes` 时进入试验路径，`AMReX_EB2_IndexSpace_STL.cpp:36` 限制其粗化。未将试验路径当作可用的分层多片输运。当前每格只有一套 D3Q19 状态，须保留 流体子区连通性判定（历史文件 `NonconvexVoxelPartition.cpp`） 和加密提示。任何加速筛选都必须保留原三角面包围盒命中的候选格。

## 3. 内置 STL 入口在每个 rank 构建完整几何

`AMReX_EB_STL_utils.cpp:516–534,664–715` 由 I/O rank 读入，以头五字节是否为 `solid` 判断格式，广播全部三角形，每个 rank 建 BVH 并保存顶点和法向。首五字节为 `solid` 的二进制文件有误判风险。[项目读取器](../../Source/Preprocess/StlSurface.cpp) 按文件长度和 50 字节记录校验，按 MPI-IO 分片保留原始 ID。EB2 内部 `prepare_grids` 还从计算域建立候选块并汇集块元数据，不能从工厂接受项目的块映射推断其 STL 也按该映射分片。

单节点用 524,288 面八面体细分球，仅测 `STLtools::read_stl_file` 含默认 BVH。每面顶点载荷实测 72 字节，即每 rank 36 MiB，另有法向、BVH 和暂存。下表按 rank 顺序列出进程峰值，包含 MPI 和 AMReX 初始化。单次计时只说明测量范围，不代表完整前处理或多节点效率。

| rank 数 | 各进程峰值 RSS（KiB） | 最慢 rank 用时（秒） |
| ---: | --- | ---: |
| 1 | 234512 | 0.838 |
| 2 | 234348、234540 | 0.892 |
| 4 | 233232、234768、233932、233872 | 1.078 |

## 决策前的接口取舍（已撤销）

| 环节 | 建议与原因 |
| --- | --- |
| 独立几何诊断 | 优先用 `EBFArrayBoxFactory` 的 `getVolFrac()`、`getCentroid()` 和格子标记检查简单平面、切格分布和网格敏感性。格面开口可取 `getAreaFrac()`、`getFaceCent()`，本次未单独核验其数值。 |
| 输入与分区 | 保留 SurfaceRouting（历史文件 `SurfaceRouting.cpp`） 的分片校验、按所有权路由和跳过子层覆盖块。原生 EB2 适合有限规模对照。生产试验若要复用 EB2 分类，先从已分片数据提供一致的节点符号和截点，再验证不会丢失任何原面片候选格。 |
| 体积和反射 | SurfelPackageWriter（历史文件 `SurfelPackageWriter.cpp`） 同时生成体积及逐面片方向支撑。ReflectedTransportWriter（历史文件 `ReflectedTransportWriter.cpp`） 从包读回体积，在第 393–401 行重算裁剪面片和扫掠方向，在第 606 行再次用凸体半空间检查零流体梯度邻格。更换算法要同步处理三处，并通过 目标行审计（历史文件 `ReflectedTransportAudit.cpp`）。单格汇总法向不能还原原始三角面 ID、顶点和每个方向的首交界。 |
| 非凸研究 | 保留 局部子区（历史文件 `NonconvexVoxelPartition.cpp`） 和 首交界支撑（历史文件 `FirstHitSupport.cpp`）。NonconvexFluidBoxes（历史文件 `NonconvexFluidBoxes.cpp`） 按最忙 rank 的格数统一安排每批 1024 格的集体点查询，子区数差异可能造成等待。应先测逐 rank 子区数、查询量与峰值，再考虑替换热点。 |

## 复现范围

工作站 AMReX 源码在 `/home/hanbo/workspace/LBM/deps/lbm3d-amrex-26.11/Src/EB`。项目基于 `8489f3d` 加当时工作树修改，370 个构建和测试输入经 SHA-256 核对，清单摘要为 `74b84c0b57fbcad71f31fd75c2815bf5930314d7128156d45016fd47c69f376b`。CPU 库开启 EB，GPU 库不参与。对照程序和日志位于工作站 `/home/hanbo/workspace/LBM/deps/lbm3d-cpu-eb-20261212/source/runs/eb2_geometry_review_20261212`，本机副本在相对项目根目录的同名 `runs` 子目录，受 Git 忽略。单独检出 Git 基线无法复现实验。以下命令在具备当时工作树和探针副本的工作站源码根目录运行。

```sh
review_dir=runs/eb2_geometry_review_20261212
cmake -S "$review_dir" -B "$review_dir/build" -DCMAKE_BUILD_TYPE=Release \
  -DAMReX_DIR=/home/hanbo/workspace/LBM/deps/amrex-26.11-cpu-omp-eb-install-20261212/lib/cmake/AMReX
cmake --build "$review_dir/build" -j 10
python3 "$review_dir/trials.py"
```

独立程序只输出标量，块上限 8³。球体对照读日志中的 `PAIR` 和 `DATA V`，其余 `DATA` 解析误差列仅用于长方体组合。进程退出成功表示对照运行完毕。未接入生产写包、未运行 T33/T34 或 GPU 物理验收，未改变非凸 STL 的生产准入条件。

## 路线变更后的稳定化审查

基线为 `8489f3d5fb994428c3f60fc421054e4f1722fb16`。审查覆盖未暂存的 AGENTS、实施任务、功能设计、项目及模块 README、IBM 方法中的 EB2 条款和这份新增记录。暂存区为空。并行任务的配置、探针、二进制 STL 和算例修改只作为工作树上下文，未对这些变更整体签署验收。本轮仅修订文档并独立复测，未改生产代码。

### 发现与处置

1. **接口与范围已修订。** [读包入口](../../Source/CaseIO/CasePackage.cpp)和[写包入口](../../Source/CaseIO/CasePackageWriter.cpp)的 Surfel 基线支持 V13/V15/V17。纠正了 V14 仍可用和流体记录仅存最细层的说法。流体体积与质心逐层写入，Surfel 和反射计划仅在最细层生成。原三角面 ID、T67 顶点和短程位级结果均限于迁移前基线。
2. **已补充双端验收要求，生产切换阻断。** [当前入口](../../Source/Preprocess/preprocess.cpp)仍调用凸体建格和反射写包。[路线矩](../../Source/Case/ReflectedTransportData.H)相对源格下角，目标行（历史文件 `ReflectedTransportAudit.cpp`）仅验流入体积。已在[方法契约](../../Source/IBM/METHOD.md#eb2-几何约定)明确坐标转换、隐式前驱和双端独立验算。还需从同一套 EB2 几何确定逐方向首交、反射终点及目标矩误差界。禁止用旧面片补足或放宽守恒容差。迁移后分别测输入几何逼近、包与 EB2 逐格一致性及离散输运闭合。
3. **构建与并行仍有阻断项。** 工作站 CPU 安装已启用 EB，项目构建与导出配置未强制检查。[连通与自交检查](../../Source/Preprocess/DistributedSurfaceValidation.cpp)只走非凸测试入口。薄板漏检和每 rank 复制全部三角面的问题尚在。已将未解析特征拒绝、分片输入、共享面所有权、跨映射读取、失败时不发布 `Complete`、负载和 I/O 测量列入[迁移任务](../../LBM3D实施任务.md#p2-ibm-eb2)。现有单节点读取数据无法评估完整前处理的调度和扩展性。
4. **求解端待验证。** 复核了碰撞后物理分布采样、[按 AA 奇偶路由](../../Source/IBM/ReflectedTransportCorrection.cpp)和[目标写入](../../Source/IBM/ReflectedTargetWriter.cpp)。本次未改变 FP64 质量归并、FP32 偏差编码、Halo 顺序或 GPU 缓冲生命周期。新包仍须验证目标槽唯一写入、跨 rank 通信及各层逐位结果。

### 切格交集复测

在工作站临时目录干净构建独立 CPU 探针，保持上文球体和网格。逐格以两边流体分数均严格介于 0 和 1 定义交集，另计交集内不满足同一 `TargetRowVolumeCloses` 的格数。每 rank 两个 OpenMP 线程。两次独立构建的六组计数一致。

| `eb2.small_volfrac` | MPI rank 数 | 共同切格 | 仅基线切格 | 仅 EB2 切格 | 交集内超差 | 全域超差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 默认 | 1、2、4 | 2690 | 0 | 0 | 2546 | 2546 |
| 0 | 1 | 2690 | 0 | 0 | 2546 | 2546 |
| 1e-4 | 1 | 2594 | 96 | 0 | 2546 | 2642 |
| 1e-2 | 1 | 2366 | 324 | 0 | 2318 | 2642 |

阈值升高改变了切格集合。交集内超差数下降不能说明守恒改善。上述数据只衡量两套几何体积的兼容性，EB2 独立输运闭合须在新路线生成后另测。

本机和工作站的 370 个输入均逐项匹配上文清单。复测使用 CMake 3.30.9、Release、AMReX 26.11 CPU EB。最终一次 `check_eb` 的 SHA-256 为 `6ee44982531b4702e8c72a3f44120e7cd5fecf2d69f61e3e4a47107390158229`，球面 STL 为 `91a7cda2760b69b831dea50a5b9ba5fdfdf8eef9acd12ae6c5b8d5b8657e1ef7`。本地归档 `runs/eb2_stabilization_20261212.zip` 的 SHA-256 为 `c23a432d5c601252ac1892c8252993812d7823712ceae7ef7ef8fbd0f1144c9a`，含输入快照、原探针、复测探针、日志及命令 `REPLAY.md`。已核对归档内容及清单。归档受 Git 忽略，避免把已终止的旧切格依赖引入正式测试。迁移验收前须将独立于旧切格的 EB2 夹具与判据纳入版本控制。

### 本轮检查

| 检查 | 结果 |
| --- | --- |
| `python3 Tools/check_module_boundaries.py`、`python3 Tools/check_style.py --base HEAD`、`git diff --check HEAD`、`git diff --cached --check` | 通过。另检查 8 份文档的行尾、相对链接和 EB2 锚点。 |
| `python3 -m unittest discover -s Benchmarks/TGV3D -p 'T*_unit.py'` | 17 项通过。 |
| `python3 -m unittest discover -s Benchmarks/RefinedSphere3D -p 'test_*.py'` | 83 项通过，2 项跳过。缺少 L5 静态基线、已完成的 B 算例和 T41 审计路径。 |
| 安装包消费者、生产写包、T33／T34／T58／T67、GPU 和扩展门槛 | 未运行。本轮无公共接口、安装清单或运行路径改动，尚无 EB2 生产包可供验收。 |

**结论**　EB2 唯一几何来源的文档与本次计数复核已收敛。EB2 生产切换阻断。并行效率、跨映射读写和球体及非凸体物理能力待验证。
