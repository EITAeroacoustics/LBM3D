# EXAFLOW_FWH_V1 面时序文件协议

移交版 1.0.0。读者首先核对格式标识。未识别的主格式、未完成的归档及引用冲突均应拒绝。数据适用三维固定面与固连于匀速旋转区域的刚性面。量纲为求解器无量纲单位。V1 未定义变形面、变轴、变转速、声学积分或真实断点文件内部格式。

## 入口及发布边界

唯一输入为 XDMF 3.0 文件。相对于它所在的目录解析配套 HDF5 的文件名，不能依赖工作目录、目录扫描或外部链接。引用形式为 `fwh.h5:/对象路径`。同一文件对内只允许一个数据文件。HDF5 是数据和物理属性的权威来源。

写完各面同一批次的全部字段和时间后刷新，再更新已提交行数。结束时刷新尾批，写入完成标志，关闭数据文件，再发布 XML。读者须核对文件版本、面名、运动绑定、时间轴、类型、形状和行数。完成文件中每面每帧只有一份场值，时间长度、帧组数、XML 时刻数与提交行数 T 一致。旧文件的后续帧不能扩大断点授权范围。

## 元信息与时间

文本为 UTF-8，I64、U64 和 F64 分别为有符号、无符号 64 位整数和双精度浮点数，样例数值按小端写入。物理量须有限。以下均为 `/Metadata` 属性。

| 名称 | 类型 | 约定 |
|---|---|---|
| format、solver_version | 文本 | EXAFLOW_FWH_V1、生成端版本 |
| units、geometry_frame、velocity_frame | 文本 | dimensionless、inertial_zero_phase、inertial_absolute |
| pressure_definition、stress | 文本 | p-p0、pressure_only，压力扰动相对参考压力，未含黏性牵引 |
| reference_density、reference_pressure、sound_speed、pressure_density_factor | F64 | 参考密度、参考压力、声速、密度偏差转压力扰动的系数。样例分别为 1、1/3、√(1/3)、1/3 |
| start_step、end_step、interval_steps | I64 | 绝对粗步闭区间和正采样间隔 |
| committed_count、complete | I64 | 已提交行数 T，完整归档的完成标志为 1 |

`/Time/step[T]` 为 I64 正绝对粗步，严格递增，均为采样间隔的整数倍，相邻步差为该间隔。`/Time/time[T]` 为 F64 严格递增的物理时刻。`/Time/segment_start[K]` 为 I64 段首行号，从 0 起，严格递增且小于 T。三者均可追加。续写沿用原时钟、编号和参考相位。按断点授权行数 P 在新前缀复制历史 [0,P)，从下一到期步追加，旧文件不改。样例步 3 和步 5 的人工断点分别得到段首 [0,1] 和 [0,2]。

## 面与区域

每个 `/Surfaces/<面名>` 的文本属性包括 surface_id（等于面名）、surface_type（permeable 或 solid）、body_id（脱体面为空串，固壁为唯一固体名）、region_id 和 normal_convention（outward）。I64 属性 ordering_version 为 1。面名在文件内唯一，声明顺序没有绑定含义。

`/Surfaces/<面名>/Motion` 是指向 `/Regions/<区域名>/Motion` 的硬链接，区域名由 region_id 指定。该组的文本属性 motion_type 为 fixed 或 uniform_rotation。后者还含 F64 属性 rotation_origin[3]、rotation_axis[3]、angular_velocity、initial_angle、reference_time。轴为有向单位向量，角速度单位为弧度每求解器时间，初相位为弧度，遵循右手定则。

设轴心 C、轴 a、角速度 ω。绕 a 的旋转角为 θ₀+ω(t−t₀)。按每个区域自己的物理时刻计算旋转 R。瞬时位置为 C+R(x₀−C)，法向为 Rn₀，面积不变，壁速为 (ωa)×(x−C)。旋转区停转时仍保留初相位。相对速度仅在采样端转成绝对流速 u=R u_rel+v_wall，回放直接使用存储值。

## 每面数组路径

下表相对 `/Surfaces/<面名>`。M、N 为本面顶点数和面元数。r 为全局时间行号，从零开始，十进制左补零至至少八位。第 0 行为 `00000000`，对应样例粗步 2。首维 i 始终对应面内同一面元，顶点坐标和变长连接流按下表解释。

| 相对路径 | 类型和形状 | 语义 |
|---|---|---|
| Geometry/coordinates | F64 [M,3] | 零相位全局顶点，XYZ |
| Geometry/connectivity | I64 [L] | Mixed 多边形流，每单元依次存类型码 3、顶点数、有序外向的本面顶点索引。索引从 0 起，至少 3 个互异点 |
| Geometry/surfel_id | U64 [N] | 面内连续编号 0 至 N−1，编号与面名组成联合键 |
| Geometry/centroid、Geometry/normal | 各 F64 [N,3] | 零相位面元质心和单位外法向。固壁由固体指向流体 |
| Geometry/area | F64 [N] | 正面积 |
| Fields/<r>/density | F64 [N] | 瞬时正密度 |
| Fields/<r>/velocity | F64 [N,3] | 惯性系绝对流速 |
| Fields/<r>/pressure_fluctuation | F64 [N] | 瞬时压力扰动 |

静态几何仅写一次。Mixed 第 i 个单元对应面元 i。不得依照 MPI 局部行号或区域枚举顺序重新编号。每帧每面元五个双精度量，共 40 字节。每面每帧三个独立动态数据集。

## XML 映射

Domain 级 Information 的 Format、GeometryFrame、VelocityFrame、CommittedCount 与元信息一致。Metadata 和 TimeIndex 分别定位 `/Metadata` 和 `/Time`。外层为 Temporal 集合，每帧为带 Time 的 Spatial 集合，各面为具名 Uniform 网格。面级 Information 的 Surface 和 Motion 分别指向面组及区域运动组，SurfaceType、BodyId、RegionId 须与面属性一致。

Topology 使用 Mixed，Geometry 使用 XYZ。Cell 属性为 surfel_id、centroid、normal、area、density、velocity、pressure_fluctuation。三分量数组为 Vector，其余为 Scalar。DataItem 直接以 HDF 相对引用定位对应数组，Dimensions 与实际形状一致，Precision 为 8。浮点用 Float，连接与面元号用 Int。HDF5 面元号保存为 U64，XML 按有符号 64 位显示，编号限于 2⁶³−1 以内。参考坐标、法向和面积随帧复用。XML 不复制运动参数或每帧几何。

样例可在 `Tests/FWH/sample/fwh.xdmf` 检查所有路径。续写验收比较数值及逻辑结构，允许分段记录和底层文件字节不同。当前版本不承诺跨平台的文件级字节一致或多节点性能。
