# FW-H 测试选择与故障定位

适用于固定可渗透面与三维独立后处理。按[项目分级](../README.md)查找最早可能出现误差的环节。下表覆盖定版时的 41 个 Python 文件。表内的文件名均相对于本目录。历史阶段编号只用于回查证据。

## 按改动合并执行

[工作站入口](run_matrix.py)默认只打印计划。目标可以是下表中的组名或单项名。组合时按固定顺序去重，执行前检查依赖、双卡映射及输出路径，首个失败会中止后续任务。独立路径可以另行指定。测试输出中的 PLAN ONLY 只代表预览。Q2 的 GPU_IDS 是未指定卡号时的占位符。显式卡号的顺序就是本地 rank 的选卡顺序。

| 组 | 实际执行项 | 适用变更 |
|---|---|---|
| cpu | reference、reader、axis | 独立参考和生产读者 |
| input | controls、effective | 输入与生效配置，含空 rank 和短写 |
| buffers | auto_buffers、storage | 批量、分卷及容量保护 |
| sampling | reference、sampling、series | 采样时钟、MPI 路由和写卷。改续算时加 resume |
| surface | composite、seams | 跨层面、WLS-8 和数值一致性。几何构建改变另跑 geometry 和 package |
| archive | reader、axis、integrity、trust | 版本、时间轴和双读者完整性 |
| resume | reference、restart、integrity | 断点恢复与父段授权 |
| resources | axis、post_resources | 后处理输入与内存预算 |

从项目根目录执行。RUNTIME 为解包后含 bin 的根目录。表中 15 个单项覆盖日常选用的 Q0～Q2 路径，其他检查按下面的触发表单独运行。这里的 Q2 表示该命令会实际启动求解器，包括只为资源测试生成归档的情形。

```bash
# 预览跨段读取与续算的并集，integrity 只列一次
python3 Tests/FWH/run_matrix.py archive resume
# 快速读者检查，未启动求解器
python3 Tests/FWH/run_matrix.py cpu --post "$POST" --run
# 仅在已分配物理卡 2 和 3 时使用
python3 Tests/FWH/run_matrix.py cpu composite --runtime "$RUNTIME" --gpus 2,3 --run
```

Q2 需显式指定两张不同的已分配卡。sampling 和 series 需要 --build 指向含采样测试程序的 CUDA 构建目录。series 和 restart 还需要同一交付包的 verification/bin/lbm3d。seams 需要 --build 中的验收程序和 --report 指定的新文件。报告目录须支持硬链接。若同名文件在运行期间出现，保留原件并返回失败。运行前按候选清单核对构建身份。矩阵不自动启动长时钟专项、数值收敛、性能扫描或定版验收。

## 无 GPU 快速检查

从项目根目录运行。使用 Python 3、NumPy、h5py。涉及生产读者时另需 MPI 启动器及匹配的后处理可执行文件。将 POST 指向其实际路径。

```bash
bash Tests/FWH/run_cpu.sh reference
bash Tests/FWH/run_cpu.sh reader "$POST"
bash Tests/FWH/run_cpu.sh axis "$POST"
# 首次接入或联合复核可用下面一条替代以上三条
bash Tests/FWH/run_cpu.sh all "$POST"
```

脚本按顺序执行，首错返回非零，禁用 GPU 和 Python 断言优化。只核对时钟可直接用 `python3 -B Tests/FWH/check_clock.py`，须保持断言开启。无需用生产求解器生成测试归档。

| 级别和入口 | 覆盖与首查位置 | 工作站单次耗时 |
|---|---|---|
| Q0 reference | `check_clock.py` 枚举 5760 个时间窗及断点切片。只验证参考算式，生产时钟另查 controls 和 restart | 计时显示 0 秒 |
| Q0 reference | `check_v1.py` 生成父子段与空段，内部调用 `read_demo.py`，检查 8 个损坏样例 | 约 1 秒 |
| Q1 reader | `check_versions.py` 验证旧版数据重排、父段前缀、拒绝混链及观测点顺序。首查版本解析和 ID 映射 | 约 7 秒 |
| Q1 axis | `check_axis_budget.py` 检查 CSV 预算、65536 与 150000 帧的时间轴估算、短尾块及索引 4096 处损坏 | 约 12 秒 |

2026-12-17 本地工作站实测，按整数秒记录。使用[定版输入](Final_candidate.sha256)与[安装清单](Final_runtime.sha256)核验后的程序，最多两个 CPU 进程。四项通过。缺失程序、未知模式、漏参和多参均返回 2。该入口不检查 GPU 采样、实际写盘、当前版双读者完整性或物理精度。

## 按改动选取生产路径

| 级别 | 触发条件 | 先查 | 再查与判别 |
|---|---|---|---|
| Q1 | 几何、对齐、层级归属 | `check_geometry.py` | `check_package.py` 核对换分区读包。XDMF 变更用其 --pvpython 调用 `check_preview.py` 实读 |
| Q1/Q2 | 用户输入、生效参数、资源自动管理 | `check_controls.py`、`check_effective.py` | 批长与分卷用 `check_auto_buffers.py`。观测点及内存、磁盘边界用 `check_post_resources.py` |
| Q2 | 采样时钟、AA 奇偶步和路由 | `check_sampling.py` 对照关闭采样时的状态 | 内存值正确而文件不同，用 `check_series.py` 比较写卷和回读 |
| Q2 | 跨层面、WLS-8、跨分区数值 | `check_composite.py` 查包身份、均匀场、计划损坏拒绝 | `check_seams.py` 独立验边、矩、权重、混层样本、空 rank 及续算后两域结果。两者的反例不同 |
| Q2 | 写入发布、断点和读者信任 | `check_storage.py` 查容量及尾卷失败，`check_restart.py` 查断点授权和时间边界 | `check_integrity.py` 对照双读者，`check_trust.py` 覆盖描述符、零帧与 FP64 时间分辨率。需要故障注入时保留钩子构建 |
| Q2 | 历史重排与积分窗口 | `check_rebind.py` 查分区和短历史窗 | 若改动积分公式，再做 Q3。仅结果文件可读不能判定重排正确 |
| Q3 | 时域差分、频域相位、源项 | `check_eitfwh.py --post …` 联合调用 `check_post.py` 和 `check_frequency.py` | 解析源、静止与来流联合测试用 `check_r4.py`。分开检查支撑格心传播、传播到质心、质心纯插值与总采样、观测点积分误差，见 [R4](R4_validation.md) |
| Q3 | 传播或空间、时间离散改变 | `check_acceptance.py` 短程插值与声学，`check_pulse.py` 做网格收敛 | `check_band.py` 仅在频带、采样建议或离散方法变化时复核。R4 的两档不能替代完整收敛曲线 |
| Q4 | 实测性能或内存问题 | 前处理 `measure_preprocess.py`，采样 `measure_sampling.py`，写盘 `measure_output.py`，积分 `measure_scale.py` | `measure_e3.py` 用于分阶段配对诊断，需相应的基线及计时构建。匹配用例和重复口径后再复用计时 |
| Q5 | 安装、打包、迁移、恢复 | `check_runtime.py` 查构建依赖与安装文件 | 独立目录运行 [installed_delivery.sh](../Core/installed_delivery.sh) 的 --fwh，再用 `check_delivery.py` 查旧程序迁移和恢复。未提供 --legacy-runtime 时不认定迁移通过 |

### 运行约束

- 先按[定版说明](FINAL.md)确认集成基底。针对新候选重建清单，已冻结的摘要只用于原候选。按[审查命令](Release_review.md#复现)核对二进制类型。测试专用采样目标、生产求解器和带钩子的验证程序不能互换。
- 两卡工作站必须显式指定可用卡号。例如分配卡 2、3 时设置 `CUDA_VISIBLE_DEVICES=2,3` 和 `LBM_GPU_MAP=2,3`。采样脚本另传 `--max-ranks 2 --gpus 2,3`，写卷和续算另传 `--light --gpus 2,3`。这三个脚本默认规模可达四卡。两卡短测不能签署四卡或多节点验收。
- 生产时钟和续算有改动时，即使 Q0 通过仍需跑对应 Q2。归档发布改变时，同时检验失败路径和恢复路径。读者兼容、真实旧版迁移和新版本断点重启各有独立判据。

## 退出例行调度的项目

| 项目 | 处置与重访条件 |
|---|---|
| `read_package.py` | 只认识 F0 四面型单块样例，归入历史复现。生产包用 package 与 seams 验证 |
| `check_interface.py`、`check_positive.py` | WLS-8 已选定，停止重复比较备选支撑和约束权重。只有重开算法选型或研究极端布局时复测。保留生产模板独立重构 |
| `compare_derivatives.py` | 二、四阶选型数据保留。仅在差分或采样间隔建议调整时重做抽帧研究，保留两种生产差分的回归 |
| `check_amr_pulse.py` | 仅在重启粗细界面传播研究或层间传播算法变化时考虑。跨层采样几何与 WLS-8 检查继续执行 |
| `check_frequency.py`、`observer_csv.py` | 均无独立主入口。前者由 post 调用并为 R4 提供参考函数，后者用于生成观测点。直接运行退出 0 不计通过 |
| 同一输入的重复执行 | 联合测试带 --post 已执行 post 和频域检查，不再用相同样本重复跑 post。已有独立样本时仍可单跑 post。package 使用 --pvpython 后不对同一份文件重复预览，安装包中的独立文件另验 |

五份退役试验的原始代码由[定版标签保留](HISTORY.md)。当前目录保留 36 份原有 Python 文件及新的矩阵入口。旧版清单、结果和原始指标保持原样，校验旧候选请使用对应标签。此次执行与清理范围详见[复核记录](Matrix_review.md)。
