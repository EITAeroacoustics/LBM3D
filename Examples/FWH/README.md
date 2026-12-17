# 固定可渗透面积分面采样

[打开离线概念手册](index.html)，了解几何对齐、采样时钟、参数默认值和分辨率估算。以下说明用于实际运行与排错。

将本目录的全部 inputs 文件和 `observers.csv` 复制到一个空的可写目录。示例在均匀流中定义四类固定面，求解只选择 near 和 far 两个 L2 长方体。求解器输出面元面积质心处的无量纲密度和三分量速度。声学积分由独立后处理程序完成。

## 跨层使用

示例中可将 near 的 lower_corner 改为 27 24 24，让左侧穿过 L1/L2 界面。另建空目录运行，按预检确认基准层。此时 wake 组按 L1 计时，即使 far 全部在 L2 也与 near 同时采样。若要保持 far 的 L2 频率，应另建一组并从 wake 中移除 far。下表的帧数和行数仅适用于未修改的示例。

新算例使用当前前处理生成的案例包。已有作业先按[版本与恢复](#归档移交与校验)区分案例包、断点和声学归档。批长与卷长默认自动选择，按组可分别覆盖。start_l0_step 与 end_l0_step 按 L0 绝对步填写，interval 按组基准层步填写。起点默认 0，新算例包含初态。续算仍按原时钟相位，continue 从断点继承原始起点。

声学参考密度必须为正，参考速度模必须小于声速 1/√3。开放边界可继承，continue 从授权断点继承。闭域或周期域新算例及 new 须显式提供两项。FWH_WARNING 提示本段无新增帧时，核对起止步、间隔和停机条件。已有授权历史仍然有效。

## 自动批量与分卷

普通采样组只需 surfaces 和 interval。按目标 MPI 进程数运行求解器预检，程序使用实际分区，并在每次启动时重新规划。需要手动调优时，可独立加入以下任一项。

```ini
fwh.max_buffer_mib_per_rank = 128
fwh.group.wake.batch_frames = 8
fwh.group.wake.frames_per_file = 400
```

- 三项均为可选正整数。省略表示自动，不能用 0 代替省略。默认每进程以 64 MiB 为全部采样组锁页写缓存的软目标。显式批长与活跃自动组的单帧占用允许突破软目标，摘要标记 above_target。填写 max_buffer_mib_per_rank 后为硬上限，最低所需字节数超限时启动失败，不偷偷缩小用户指定的批长。该上限不含采样计划、GPU、MPI、HDF5 或分配器开销。
- 每个进程按实际本地面元数同时预算所有组，每行 32 B。自动组共同增加批长至各自上限，最多 32 帧。受单次传输计数、短窗口、每卷容量及断点封卷约束。取所有进程可同时承受的结果，空进程仍参加集体写入。
- 自动卷长以 1 GiB 为目标，按含分块填充和两条时间轴的单帧字节数向下取整，范围为 1～65,536 帧。单帧可超过目标，元数据另计。断点提前封卷，未知停机时间不假设剩余总帧数。不改变采样频率或补帧。
- FWH_REQUEST 给出输入或 auto。FWH_GROUP 的 batch、frames_per_file 是规划值，batch_source 和 volume_source 说明来源。resident_frames 为实际预留的帧数，可能小于指定批长。FWH_LOCAL 按进程显示本地行数和锁页写缓存字节数。FWH_BUFFER 给出各进程合计后最大值和预算模式。

## 运行

设置 LBM_ROOT 为解压后的 lbm3d 根目录，并将其 bin 加入 PATH。每个求解进程须按作业环境绑定一张 GPU。可用单卡执行全部求解步骤，也可在续算时改变进程数。下面的命令假定已完成设备绑定。

```sh
mpiexec -n 2 lbm3d_preprocess --check-config preprocess.inputs
mpiexec -n 2 lbm3d_preprocess --config preprocess.inputs
mpiexec -n 1 lbm3d --check-config run.inputs
mpiexec -n 1 lbm3d --config run.inputs
mpiexec -n 2 lbm3d --check-config continue.inputs
mpiexec -n 2 lbm3d --config continue.inputs
python3 "$LBM_ROOT/share/lbm3d/Tools/read_fwh.py" sound-02
```

预检只检查和报告。前处理预检仍执行几何重建和支撑检查，复杂案例需要相应的 CPU 时间与内存。确认各面实际坐标、层号、插值支撑、每帧字节数、峰均负载比和预计卷数后再运行。读取器需要 Python、NumPy 和 h5py，仅在后处理时使用。

| 产物 | 预期内容 |
| --- | --- |
| package-fwh/Fwh/Geometry.xdmf | 前处理静态预览，与同目录 Geometry.h5 一起保留 |
| sound-01/wake | geometry.h5 和两卷样本。每帧 3,584 行，L2 第 100 至 108 步 |
| state_26 | 包含 FwhSegments 的完整 AA 断点，授权第 100 至 104 步 |
| sound-02/wake | 新几何和一卷四帧，第 105 至 108 步。读取器沿父链返回九帧 |

每行四个 FP64 分量，依次为 rho、ux、uy、uz。时间间隔按本层时间步计算。改变 MPI 分区后行序可能变化，按面名和 surfel_id 对齐。独立读取器中的 Series.frames() 已将每段重排到末段的行序。count 仅统计末段帧数，total 统计整个授权序列。

## 观测点 CSV

lbm3d_post 的 --config、--check-config 和 --verify 均须提供 `observer.file = observers.csv`。相对路径从运行工作目录解析。使用[示例点表](observers.csv)，按行填写虚拟麦克风。不得使用旧内联坐标键。

```csv
id,x,y,z
downstream,100,26,26
side,34,60,26
```

首行固定为 id,x,y,z，至少一条记录。使用逗号分隔，支持 UTF-8 BOM、CRLF 和简单双引号字段，忽略空行。id 大小写敏感、唯一，限 1～64 个 ASCII 字母、数字、点、短横线或下划线。坐标必须是有限数，采用与积分面相同的无量纲惯性坐标。积分要求每个观测点位于全部所选面外。按行顺序从 0 编号，结果保留 /面名/编号 路径，并在该组保存 observer_id 和 position 属性。可更换点表重新后处理，无需重新采样。归档校验检查点表格式及有效数值，不做接收点积分或选面裁剪。

## EITFWH 时域后处理

两种模式的完整配置及 HDF5 属性见[后处理接口](../InputNames.md#eitfwh)。

上面的九帧用于演示断点和续算，不能覆盖本例的传播时差。下面从同一 package-fwh 重新采集 109 帧，无需重做前处理。如果从空目录开始，先执行上面的两条前处理命令。不要在同一输出名上重复运行。

~~~sh
mpiexec -n 1 lbm3d --check-config acoustic.inputs
mpiexec -n 1 lbm3d --config acoustic.inputs
mpiexec -n 2 lbm3d_post --check-config post.inputs
mpiexec -n 2 lbm3d_post --verify post.inputs
mpiexec -n 2 lbm3d_post --config post.inputs
~~~

[采样输入](acoustic.inputs)使用单卡，结果写入 sound-long。[后处理输入](post.inputs)使用 CPU MPI。预检不写文件，检查几何、授权父段、卷头和时间轴，报告有效样本数。实际计算时逐批检查密度和速度，对有摘要的归档逐卷比对所选面的内容。结果写入 pressure.h5，均匀流预期接近零声压。

| 参数 | 说明 |
|---|---|
| post.module | eitfwh，静止可渗透面三维时域或频域积分 |
| input.directory、input.group | 目录必填。末段 Complete 只有一个组时自动选择，多组时必须指定 input.group。相对路径从工作目录解析 |
| input.surfaces | 空格分隔的面名。省略时取组内全部面，每张闭合面单独计算 |
| observer.file | 必填，观测点 CSV 文件路径 |
| eitfwh.derivative | 省略时采用 central4 四阶中心，central2 为二阶中心。仅用于时域 |
| input.batch_frames | 每批新帧数，默认 16。减少批长可降低内存需求，跨批保留差分所需的样本 |
| resources.max_memory_mib_per_rank | 可选正整数，单位 MiB。限制每个 MPI 进程的估算工作数组峰值。省略时只报告预算 |
| output.file | `--check-config` 和 `--config` 必填，`--verify` 可省略。父目录须存在、可写且支持硬链接。最终文件及 .partial 均须为未占用的名称，含悬空符号链接也拒绝。集体关闭后排他发布。若其他作业抢先占用最终名称，保留原文件和未发布的 .partial，确认归属后再清理 |

以 /near/0 为例，time 为接收时间，p_thickness 和 p_loading 分别是厚度、载荷声压，p_total 为两项之和。四个一维 FP64 数组只含完整有效窗。观测点从 0 编号，分别记录 position 和 delay_range。不同面或点应按 time 对齐。此例 near 的两个点分别有 77 和 76 个时间样本，far 分别有 64 和 74 个。全部输出为无量纲值。

### 观测点与资源预检

生产版 lbm3d_post 仅使用三维模型。--check-config 和 --config 在创建结果文件前逐面检查坐标、传播时延、可用时间窗和资源。--verify 只校验源归档，不做积分资源预检。

- 内置长方体取实际六面，轴向圆柱取实际端盖和给定半径，球体取给定球心和半径。隐函数面按归档顶点环与质心形成三角扇，通过分布式有向立体角判断内外。面上、面内及无法可靠区分的点会引发错误。错误中的 group、surface、observer 和 position 用于定位输入。实际几何与原始请求可能有偏移。
- EITFWH_MEMORY 按面报告各进程工作数组估算峰值的最大值 peak_rank_bytes。各面依次计算，整体取最大值。sample_bytes 包含一批新帧和差分历史，receiver_bytes 包含本面全部观测点的时域缓存或复频谱。geometry_estimate_bytes 是几何暂存估算。超过预算时先判断哪一项最大，再缩短批长、拆分观测点或频点、增加进程数。增加进程数不能消除每进程保留的接收缓存。
- 三种模式共用点表和时间轴预算。csv_peak_bytes 估算读取及解析 CSV 的阶段峰值，包含原文、字段暂存、坐标、ID、去重索引和频格。根进程在分配前检查文件长度，读取后估算行数与最长行的代价，超限时在广播原文前停止。表长仍受 MPI 单次文本广播的 INT_MAX 字节上限约束。若点表超限，可拆分观测点任务并分别指定结果路径。
- axis_bytes 是每进程同时读取的步号和时间两列的保守上限。每轮最多 4096 帧，共 64 KiB。按授权总帧数估算短序列上限，实际按卷分块读取。估算区分读轴、积分和跨段重排的并发数组，与点表解析峰值取最大值。--verify 全组检查，不分配积分结果。
- 频域多批积分按面显示 `phase_cache_bytes`，表示各进程预计缓存的传播相位字节数的最大值。程序用当前段的面元顺序复用相位，每进程最多 16 MiB，已计入 `peak_rank_bytes`。预算有限时只缓存部分观测点，或逐批直接计算。只有一批的段、时域和整组校验均不分配相位缓存。无需设置新参数。
- 该预算不限制进程 RSS，未计入 MPI、HDF5 内部缓存、运行库和分配器等开销。设置上限时应另留余量，且要考虑同一节点的进程数。预算参数不影响求解器显存。
- EITFWH_STORAGE 使用输出父目录的实际文件系统。payload_bytes 是所选所有面和观测点的数据集净字节数，另预留每个文件 64 KiB、每张面 4 KiB、每个面点组合 16 KiB，合计为 required_bytes。最终硬链接发布不重复计费。已知空间不足时拒绝启动并给出 deficit_bytes。status=unknown 表示无法查询容量，允许继续但未确认空间。配额、并发写入和运行途中空间变化仍可能导致失败。

## 直接频域 FW-H

使用上面的 sound-long 采样结果即可运行[频域示例](frequency.inputs)。均匀流示例用于检查零声压，实际声源请按目标频带选频。

~~~sh
mpiexec -n 2 lbm3d_post --check-config frequency.inputs
mpiexec -n 2 lbm3d_post --config frequency.inputs
~~~

- 省略 eitfwh.domain 时，有 eitfwh.bins 则推导为 frequency，否则为 time。显式选择与频格或导数设置冲突时拒绝。选择 frequency 后必须给出 eitfwh.bins，并移除 eitfwh.derivative。频域使用 iω 求导。
- bins 填严格递增的整数 DFT 序号，范围为 0 到 floor(N/2)，N 是含授权父段的总帧数。采样间隔 Δt 为所在层步长乘以采样间隔步数。第 k 项频率为 k/(NΔt)，本例 N=109、Δt=0.25。
- spectrum.h5 中每个面和观测点分别保存 bin、frequency 以及 p_thickness、p_loading 和 p_total 的 _real、_imag 分量。单边复幅值参考首帧源时间 phase_origin，采用 exp(−iωt) 变换。复数模为无量纲峰值，非 RMS 或功率谱密度。
- 全段矩形窗，按周期延拓。优先截取整周期或足够长的稳态采样。非整周期可能泄漏，零频与偶数帧的 Nyquist 项不加倍。Nyquist 项仅按正频延拓约定输出，不用于判定相位精度。频域按所选频点直接累加，适合少量频点。

## 生效配置与错误定位

运行前先按正式分区执行 `--check-config`。预检只打印摘要。正式建案和求解还将摘要作为注释写入本次运行的 `.inputs` 记录，保留原始输入以便复算。

| 在日志中查找 | 重点核对 |
|---|---|
| `FWH surface=` | 建案的请求位置、实际位置与面身份 |
| `FWH_EFFECTIVE` | 启动模式、输出目录、参考量、每进程缓存目标或硬限制和预计缓存峰值 |
| `FWH_EFFECTIVE_GROUP` | 面序、几何和布局身份、绝对 L0 窗口、基准层间隔、采样时间间隔、继承帧数与本段计划帧数、批长、驻留帧数和卷长 |
| `FWH_AUTHORIZED` | 每组沿直接父段向上追溯的段身份、目录、授权卷数和帧数、末步和摘要 |
| `EITFWH_EFFECTIVE`、`EITFWH_AUTHORIZED` | 后处理选组、选面来源和数量、观测点文件、积分域、差分、读批长、内存估算和逐段读取范围 |

`*_source` 说明值的来源。`input` 为显式输入，`default` 为默认值，`auto` 为本次自动规划，`boundary` 来自开放边界，`package` 来自案例包，`checkpoint` 来自断点，`ancestor` 表示祖先路径。后处理使用 `manifest` 和 `archive` 表示清单及归档，`bins` 和 `domain` 表示由频格或积分域推导。`--verify` 校验整组，显示 `full_group`，积分域及导数显示 `not_applicable`。

排错时先定位输入文件或 Complete 中的键。缺键时搜索完整键名，错误整数按文件和行号查找。观测点空间检查失败时按 `id` 和 `csv` 原始行定位，空行也计入行号。HDF5 字段打开失败时查文件名和 `field`。非物理样本的 `frame`、`row`、`component` 从零开始，分别指卷内帧、该面数据行和密度或速度分量。

## 调整与排错

- 先看 FWH_PLAN 的 max_rows 与 rows 除以进程数得到的平均行数，再核对 remote、max_send、max_recv。流场格数均衡仍可能出现面元热点。对比映射时固定同一几何、进程数、批长与卷长。
- 若 FWH_PART 的 max_seal_s 累计耗时较高，先在允许的恢复窗口内增加 frames_per_file，再单独调整 batch_frames。预留锁页内存会随批长增加。不要根据单机短测固定所有算例的批长。
- 后处理先比较 EITFWH_RUN 的 plan_s、total_s，再检查 EITFWH_SCALE 的 geometry_s、rebind_s、integral_s 和 output_s。多点一起计算可复用源项。内存受限时按观测点分组，每组使用不同 output.file。output_s 包含 MPI 归约和 HDF5 写出。

- 几何或支撑预检失败时，移动采样面或调整加密区，确保支撑来自有效流体区。跨相邻层采用 WLS-8，组间隔按非零支撑最低层的更新步计数。更改几何需要重新生成案例包。
- 各组间隔均为正整数。选取待测最高频率时给 Nyquist 上限留出余量。单纯抽帧不会滤除高频。
- 批长与卷长无需整除，零帧组不分配批缓存。缩短卷长会增加封卷次数，实际保存断点也会封卷。预检时先看 FWH_GROUP 的帧数、分块填充和卷数，再看 FWH_BUFFER 的每 rank 最大批缓存与 FWH_PLAN 的设备和锁页内存峰值。各项不代表整机剩余内存。
- 性能诊断时，FWH_TIME 按基准层报告建表、采集、导出同步、MPI 等待、回传提交和插值耗时。FWH_PART 按卷报告回拷、批写与封卷耗时，批写包含文件准备、选区和摘要、集体写入。各阶段取各自的 rank 最大值，通信与计算可能重叠。FWH_CHECKPOINT 为 I/O rank 准备 FW-H 断点记录的时间，包含在 LBM_CHECKPOINT 总耗时中。
- 启用 FW-H 后，求解器的 --check-config 和正式启动都按文件系统输出 FWH_STORAGE。required_bytes 包括静态几何、计划样本（含分块填充和两条时间轴）以及同设备上的 AA 断点数据与块索引。不同设备分列。临时文件以硬链接发布，不重复计费。metadata_allowance 按每个预计文件或断点单元 64 KiB 提醒，不作为硬门槛。HDF5 元数据、子文件、其他诊断、并发作业和配额都可能影响实际余量。
- insufficient 会拒绝启动。tight 表示余量小，unknown 表示可用空间查询失败，estimate 仅表示本次估算有余量。请另查用户配额。停止步未知时，开放时间窗按每组再采一千帧报告增量，additional_frames_per_group 以各开放组增加相同帧数计算，未预留其间所有未来断点。
- 开卷、断点和正常结束前再次核算。运行中失败时不要将未发布的目录视为完整段。释放空间或更换路径后，从已有 Complete 且授权有效的断点继续，使用新的输出目录，保留被引用的父段和旧卷。
- 目标目录须全新，父目录存在且支持同目录硬链接。重新运行请更换输出名与断点前缀。保留完整断点及其全部子文件。
### 从已授权断点继续

[continue.inputs](continue.inputs) 中的 FW-H 设置只需两行。

```ini
fwh.output_directory = sound-02
fwh.restart_mode = continue
```

- 另按求解器要求指定案例包、黏度、restart.path 和停止条件。continue 读取完整断点中经过摘要校验的 FwhSegments。按原面序恢复全部组、参考量、起点、间隔和结束步。可只写某个组的覆盖项，其余组仍会恢复。显式参考量须成对填写并完全一致。禁止改组名、面序、起点和间隔。
- **旧输入迁移**　若旧作业通过省略 end_l0_step 延长有限窗口，现在须显式填写更晚的绝对 L0 结束步。只允许无漏帧延长，不允许缩短窗口。无上限窗口继续保持无上限。仅修改 run.max_steps 不会延长有限采样窗口。
- 当前作业按实际分区重新确定缓存和卷长。要覆盖某一组可单独填写 fwh.group.wake.batch_frames 或 fwh.group.wake.frames_per_file。旧输出搬迁时用 fwh.parent_directory 指定直接父段根目录，保留祖先相对位置。程序不扫描替代分支。指定 new 时需重新定义采样组，按新时钟从恢复步之后开始，不读取父段。
- new 和 continue 都会推导恢复后的首个计划层步。此步及序列首步均不得超过 2⁵³，即使当前窗口已经结束。若超界，请检查起点、间隔和断点选择。程序不会修改原采样相位。
- 预检查看 FWH_RESTART 中的 parent_run、授权卷数 authorized_parts、累计帧数 cumulative_frames、基准层下一计划步 next 和生效窗口。next 超出窗口时不采新帧。FWH_BUFFER 显示参考量来源，FWH_GROUP 显示本段新增帧数。预检和运行都会按当前分区读取并校验授权历史。
- 缺少 Complete 时不可手工补标记。仅使用完整断点授权的已封存前缀。丢失授权卷时请恢复原卷，或选择更早的有效断点。继续采集会读取并核验授权历史，应预留相应的存储访问时间。


建议各段用同级目录。若子段位于已授权祖先目录内，`FWH_WARNING nested_output` 提醒清理祖先目录也会删除子段。该布局允许使用，搬迁或清理时须保留完整授权链和相对路径。

### 归档移交与校验

先确认需要继续推进流场，还是仅分析已采集的声学数据。单独的声学归档无法恢复 AA 流场。

| 已有文件 | 操作 |
|---|---|
| 已发布的 V1 或 V2 声学序列 | 直接用当前读者校验和积分。旧段缺内容摘要，移交时另保留可信原件 |
| V21 案例包中 FW-H 子布局 2 和原断点 | 继续原作业须保留原程序与旧包。切换到当前程序时重新建案并开始新采样序列，不替换旧包或改写版本号 |
| 当前案例包与完整 AA 断点 | 原序列使用 continue，另建输出目录。旧 V1 采样断点不能直接续接 |
| 已发布 V3 末段，需要搬迁或恢复 | 复制末段、各级祖先几何与获授权的样本卷，保持相对位置。在目标目录执行整组校验 |

含 FW-H 的 V21 案例包现在要求 Fwh/Geometry.h5 子布局 3。面标识同时绑定形状参数、对齐前后位置、切割尺度、拓扑和插值模板。旧子布局缺少形状摘要，需重新前处理。请保留旧运行环境和原包完成已有续算，重新生成的面标识不承接旧采样段。

新归档的 Complete 与断点中的 FwhSegments 使用 V3，声学时序 H5 数据集布局沿用 V2。请同时更新求解器和两个读取器。复制时按原目录结构保留所有被授权的祖先卷与 geometry.h5，几何文件须逐字节复制。不要用 HDF5 工具重打包原文件。

| 操作 | 范围 |
|---|---|
| `lbm3d_post --check-config post.inputs` | 检查所选组的授权、几何、卷结构、时间轴与摘要链，并检查声学配置。跳过样本值。 |
| `lbm3d_post --verify post.inputs` | 扫描 input.group 的所有面和授权卷，包括 input.surfaces 未选的面。只读，不生成声压。 |
| `lbm3d_post --config post.inputs` | 随积分验证选面样本。遇到错误不发布结果，遗留的 .partial 不可用。 |
| `python3 Tools/read_fwh.py sound-long` | 全量验证所有组。加 `--structure` 跳过样本值。 |

本例的最小声学校验文件 `verify.inputs` 如下。将 `observers.csv` 放在运行目录。多组时逐组填写 `input.group`。

```ini
post.module = eitfwh
input.directory = sound-02
observer.file = observers.csv
```

```sh
mpiexec -n 2 lbm3d_post --verify verify.inputs
python3 "$LBM_ROOT/share/lbm3d/Tools/read_fwh.py" sound-02
```

示例按断点授权读取父段前五帧与子段四帧。父段后来写出的尾卷不属于这条子链。只要末段完整且授权前缀可校验，父段独立的 Complete 缺失也可以读取子链。若授权卷损坏，先隔离问题副本，从可信备份逐字节恢复对应卷，再重做上面两项检查。只有父段独立发布所需文件齐全时才能单独读取父段。

若正常停止早于某组的起采步，零帧组仍可用 --verify 验证几何、授权链和封存摘要。积分要求有样本且满足差分或频域帧数要求。时域预检要求多点时间轴的采样间隔大于末点 FP64 相邻可表示数间距的两倍。遇到 time resolution 错误请检查观测点距离、坐标单位及采样间隔。

单组归档的 MPI 校验需要 `post.module = eitfwh`、`input.directory = sound-long` 和 `observer.file = observers.csv`。多组另填 `input.group`。校验覆盖整组所有授权面，不按积分选面、观测点或频格截取。可设置 resources.max_memory_mib_per_rank 限制每进程估算工作区，检查几何、读取批次、重排和时间轴，不分配积分及输出缓存。估算不含库内部开销，不能代替实际 RSS 限制。大归档优先使用 MPI 分组验证。Python API 可调用 `Series(root, group).verify()`。若使用流式 frames()，需迭代到结束才会完成末卷与整段比对。

V1/V2 可读。若历史中有旧段，日志显示 `legacy_missing_digest`，这些段只能核对结构、时间和数值合法性，无法证明原始样本未改写。V3 的 `coverage=sealed` 说明摘要存在，完整验证还需看到 full 模式成功退出。发现错误时按日志定位段、组、面或卷，从可信副本恢复后重新校验。校验用于发现意外损坏，不提供恶意篡改防护。
