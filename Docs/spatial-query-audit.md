# 空间搜索与通信审计

基线为 main 的 `86f3fdd4e90c`。静态复核时 main 已到 `12ca85942b90`，期间两次提交涉及配置关闭与检查点计时，未改变下述直接相交和全局交换计数。此前 T1 的编译、MPI 运行、数值对照和资源测量见[空间查询验证结果](spatial-query-results.md)。工作树另有几何、支撑表尺寸检查、多域和求解器等并行修改。比性能时应固定这些改动，保留双方完整差异和构建配置。

## 范围与结论

基线 Source 中有 240 个 C++ 源文件和头文件。直接调用 `.intersections(` 的 40 行分布在 23 个文件。按模块分为 Application 6、CaseIO 2、IBM 4、LBM3D 4、Model 1、Output 3、Preprocess 8、Refinement 6、Sampling 5、Solver 1。另筛出 30 行按布局尺寸循环的候选，以及 16 行直接调用 MPI_Alltoall 或 MPI_Alltoallv 的代码。以下统计是源码位置，运行次数取决于输入、分区和是否命中已建好的计划。

```sh
git ls-tree -r --name-only 86f3fdd4e90c Source | grep -E '\.(H|cpp|cu|cpp\.in)$'
git grep -nE '\.intersections\(' 86f3fdd4e90c -- Source
git grep -nE 'for .*([Bb]oxes|layout|grids|BoxArray|boxArray).*size\(' 86f3fdd4e90c -- Source
git grep -nE 'MPI_Alltoallv?\(' 86f3fdd4e90c -- Source
```

结合单元归属、分箱、遍历、建表及表的使用方检查这些候选。优先处理随面元、单元或方向数重复的搜索。保留需要全局一致布局、独立验算或特殊边界语义的遍历。

| 位置 | 原工作量及重复原因 | 本轮处理或保留原因 |
|---|---|---|
| [EB2 采样计划](../Source/Preprocess/EbSamplePlan.cpp) | 每个流体记录的 18 个非静止方向都可能重新定位同一个接收单元 | 直接用所属块号。跨块目标、周期移位后的前驱和请求去重仍按有效格判定 |
| [IBM 审计基线](https://github.com/EITAeroacoustics/LBM3D/blob/86f3fdd4e90cf86c11481c1bde5c7fc00d5546b2/Source/IBM/SurfelGrid.H) | 反射路由、目标行、布居收集、槽位写入、碰后采样与 Surfel 采样各自查归属 | 共用单元查询。每次建表复用上一个有效块和交集缓冲。保留奇偶步槽位、局部编号、不可达单元和严格归属的不同语义 |
| [包写入](../Source/CaseIO/EbPackageWriter.cpp) | EB 工作量和进程无关的块对统计分别定位目标 | 复用查询实现，各阶段独立计数。两表含义不同，保留原有归约和归档顺序，不为所有路径另存目标表 |
| [分区代价](../Source/Application/GridMappingPlan.cpp)、[固体粗化](../Source/Preprocess/SolidCoarsening.cpp) | 全块构图、候选分区打分、整层投影后再排除受保护块 | 同层膨胀和父层相交共用接口。仅投影待检查的子块。负载优化仍需要全局块代价和完整候选评分 |
| [探针](../Source/Sampling/SamplePointPlan.cpp)、[FW-H](../Source/Sampling/IntegrationSurfaceObserver.H) | 两套从细到粗的坐标定位。FW-H 对每个去重后的支撑格又查选定层和物理坐标 | 一次定位返回层、块和格。保留两种端点判据。中心坐标不能回映到原整数格时单独复核。保留八点插值顺序和每批探针的原始行号 |
| [表面支撑](../Source/Sampling/SurfaceSupport.cpp) | 每个进程展开全部活跃块，每个障碍物再单独查询目的块，生成局部支撑表时又查询同一范围 | 先展开本地活跃块，再对需要的块取并集。仅为新建表的本地活跃块缓存交集，通信与局部支撑表复用。已有原生表不重建 |
| [支撑网格](../Source/Sampling/SurfelSampler.cpp)、[多域](../Source/Application/JointSurfacePlan.cpp) | 建立单表网格后，共享矩网格还要合并块集合。多域也要逐域检查布局 | 共享网格需各进程以同一顺序编号。不同表可有不同遮挡集合、搜索策略和生命周期。后续若建表占比高，优先评估同布局多表合并 |
| [STL 相交](../Source/Preprocess/DistributedSurfaceIntersection.cpp) | 已按三角形包围盒跨箱路由。跨多个共同箱的同一对可能重复精确求交 | 只在包围盒交集下角所在箱精判。与路由使用同一坐标映射，保留沿 x 扫描、精确几何谓词、全局最小错误编号对。最大跨度统计与路由仍需各扫一次本地三角形 |
| [EB 几何](../Source/Preprocess/EbSurface.cpp)、[审计](../Source/Preprocess/EbAudit.cpp) | 三角形分片、格线交点和传输审计分别检查覆盖、唯一归属及局部矩 | 保留保护区完整覆盖、独立错误诊断及格线索引。按点查询不能代替整片覆盖判定 |
| [科学输出](../Source/Output/ScientificOutput.cpp)、[体场](../Source/Output/VolumeOutput.cpp) | 首帧为块边界上的每个面元查询一格邻居。切片顶点需逐层判断覆盖 | 面元首次触边时查一次块邻居，再按面元精确过滤。切片的跨层顶点共享和体场裁剪保留原语义，复用已有拓扑 |
| [层间交换](../Source/Refinement/CoarseFineExchange.cpp)、[接口计划](../Source/Refinement/CoarseFineInterfacePlan.cpp)、[覆盖](../Source/Solver/CoveredCellPlan.H) | 壳层、覆盖集合和跨层发送计划都做相交 | 交换两端要求按全局块号排序。覆盖计数、壳层差集、不同方向与阶段的源目标不同，复用原有静态计划 |
| [晕层](../Source/LBM3D/HaloExchangePlan.cpp)、[壁面](../Source/LBM3D/ChannelWall.cpp)、[海绵层](../Source/Model/SpongeLayout.H) | 周期镜像、AA 工作区、反射边界、壁面取样平移和海绵层裁剪 | 晕层已有 AMReX getFB。边界面与裁剪后子块包含专用映射，保留原计划。输入、案例描述、归档、求解器的完整性检查与全场计算也保留 |
| [布局工具](../Tools/amrex_layout.cpp)、[参考布局](../Benchmarks/RefinedSphere3D/sphere_layout_reference.py)、[场对照](../Benchmarks/RefinedSphere3D/T52_layout_field_compare.py)、Tests、Postprocess | 离线布局生成、逐块读回和独立参考遍历 | 继续使用 AMReX 布局工具。保留独立校验与后处理的文件顺序和全量读取，不引入求解器依赖 |

## 前处理空间查询调整

四批前处理修改从 `ab629ac6` 开始，在 `aecf2446` 合入。合并验证覆盖 D48、D96 的 V24 元数据、科学记录、初态及海绵层，24 次计时生成的案例包均通过内容对照。独立复测中 D48 和 D96 的耗时中位数分别变化 −1.53% 和 +1.04%，不能据此推断普遍提速。

[公共查询](../Source/Case/GridQuery.H)的 `grid::Intersections` 清空并复用调用方缓冲区，保留 AMReX 返回的裁剪区域与顺序。单元、邻块和跨层查询，以及前处理的格线路由、保护区和粗化查询共用此入口。周期映射和保护区完整性仍由调用方判定。

- [EB2 表面](../Source/Preprocess/EbSurface.cpp)在互不重叠的最细层有效块上求两格保护区的交集。交集格数之和必须等于保护区格数，同时取得中心归属和所有受保护块。上次命中的单块能完整容纳新保护区时可直接复用。格线跨层路由复用查询缓冲，按进程去重。节点符号查询按原整数端点裁剪，包围盒外按流体处理。
- [EB2 几何](../Source/Preprocess/EbGeometry.cpp)用 `BoxArray::complementIn` 求粗层未覆盖部分，分片时按原块内线性索引恢复记录顺序。最细层对越过块边界的混合瓦片求两格扩展区内的缺口。缺口扩展两格后包含源格，等价于源格的保护区与缺口相交。通过保护检查后，一格梯度邻域只需检查局部数据范围。
- [输运审计](../Source/Preprocess/EbAudit.cpp)和掠切弦探测使用固定布局的 `CellLookup`。[固体粗化](../Source/Preprocess/SolidCoarsening.cpp)先检查当前块能否包含整个保护区，跨块时保留所有相交块。
- [STL 相交](../Source/Preprocess/DistributedSurfaceIntersection.cpp)直接按 DenseBins 的偏移和箱内有序索引扫描候选。精确求交、共同箱选择和错误编号规则保持原逻辑。合并验证中，关闭 STL 分箱后通过了 1、2、4 进程大面片集检查，D48 的逻辑记录与默认配置一致。

## 查询和稀疏交换边界

[GridQuery.H](../Source/Case/GridQuery.H) 借用固定的、互不重叠的单元中心 BoxArray。各建表器单独持有查询缓存，布局变更后重新构造。Neighbors 包含自身，周期移位由调用方负责。ParentOverlaps 返回父层坐标，保留部分重叠和 AMReX 枚举顺序。LayoutData 与科学数据所有权保持现状。

[表面障碍物交换](../Source/Sampling/SurfaceSupport.cpp) 去掉了一个全局计数交换和一个全局变长交换。设全局进程数为 P、块数为 B、本地可能相邻的进程数为 K、本地相交块对数为 E。

- 两端使用相同的所需块掩码。A 与 B 的三格扩展区相交，等价于 B 与 A 的三格扩展区相交。按该对称关系建立进程集合，包括只有单向数据的零计数邻居。非周期有效块的面、棱、角均包含在内。
- 对每个源块按目的进程保存源块与目的块扩展区的交集。一条记录命中同一进程多个区域仅发送一次。按源进程升序接收，本地记录直接复制。先挂接收，再发送，收发完成后释放原包。空进程也领取相同顺序的通信标签。
- 进程计数和消息描述由 O(P) 改为 O(K)，新增局部相交区域与缓存 O(E)。仍有 O(B) 的全局所需块掩码、归约和错误同步。分区交错时 K 可接近 P。不能据此推断总内存或总耗时一定下降。

剩余 14 处直接调用中，IBM 有 6 处，反射路径和 AA 槽位可能跨越直接邻居。FW-H 积分面有 2 处，固体面有 4 处，输出行和排序分区不由几何块归属决定。分布式记录有 1 处，分箱编号取模等路由可到任意进程。科学输出有 1 处，顶点候选请求可能单向，切片还可跨层。未来可用已证明覆盖所有接收方的静态图替换计数发现，不能只取当前非空发送集合。

## CPU 前处理的 DenseBins 默认配置

[CPU 前处理构建](../cmake/PreprocessTargets.cmake)中两个选项默认均为 ON，可独立关闭。仅对各自目标启用。使用 AMReX 的主机串行建箱策略，不改变 CUDA 求解器的设备数据。开启时检查日志 `SPATIAL_BINS`，按进程区分 `active=1` 和回退。

| 选项 | 改动 | 成本及回退 |
|---|---|---|
| `LBM_STL_DENSE_BINS` | 按全局箱号除以进程数所得商建本地箱，箱内沿用原排序键，按偏移和置换索引访问候选 | 额外存储候选索引、计数和偏移。候选少于本地箱上界或超出 int 范围时用原排序 |
| `LBM_SUPPORT_DENSE_BINS` | 为面元质心采样按有效块索引障碍格。局部支撑区先标记有效格，再散入该块内命中的障碍物，减少逐格有序表查找 | 保留原障碍表、有效格遍历、射线遮挡和仿射拟合。块多于障碍格时仅对有障碍的块紧凑编号。空集、稀疏单障碍或超出索引范围时回退。独立 CSV 探针仍使用 BoxArray |

## 复验顺序

1. 集成负责人重新记录 HEAD、全部差异、依赖和构建散列。运行 `python3 -B Tools/plan_regression.py --explain` 更新选测范围。CPU 前处理、CUDA 生产、带钩子的验证构建分目录。球体先小规模或 D48，最大 D96。
2. 固定输入、布局、编译器、绑定和进程数。保存未含本轮改动的对照，再用两个选项按表中顺序分别构建 OFF/OFF、ON/OFF、OFF/ON、ON/ON。前者与旧版比较公共改动，后三者与 OFF/OFF 比较分箱增量。
3. 先做 STL 分片和相交契约、[P5 支撑检查](../Tests/FWH/p5/supports.cpp)、T67 和 T70。覆盖 1、2、4 进程、空进程、同进程多块、单向数据、跨箱相交、不同分区和无可用原生支撑的路径。按选测计划补探针、层间传输、IBM 奇偶步、FW-H 和输出读回。
4. 对同布局且带原生表的 V24 包执行 `python3 -B Tests/Preprocess/compare_spatial.py old new00 new10 new01 new11`。逐块检查逻辑记录、面元顺序、支撑偏移和 FP64 权重，并比较 EbWork、EbRoutes、EbSamples。工具先验证各包自己的归档绑定与校验值，再对照实际表项，忽略 HDF5 物理偏移差异，跨布局对照沿用原有场和物理判据。
5. 分别记录前处理总时间、STL 分组和精判、障碍物交换、支撑建表、各进程峰值 RSS 和 GPU 峰值显存。验证构建的 `SPATIAL_EXCHANGE` 给出邻居、非空消息和远端载荷字节，另用 MPI 统计核对计数和归约流量。用相同工作量重复测量，报告最慢进程、中位数和波动。若发生回退，单独报告实际使用的路径。收益落在波动内时不作提速结论。
