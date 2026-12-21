# 迭代稳定化记录 · 4329fc5f

本轮为单节点关联回归，覆盖选测规则、安装回放和科学场校验。基线为 `4329fc5f9ac6f0870c404d0fa48460dfa01cc437`，分支 `codex/iterative-optimization`。生产源码、模型、AA 时序、分区、存储契约和验收阈值均未改动。本记录不作 T4 结论。

## 候选与决策

- 工作站使用 CMake 3.30.9、GCC 11.4、CUDA 12.2、AMReX 26.11、Open MPI 4.1.2、UCX 1.12.1 和并行 HDF5 Subfiling。CPU 为 MPI/OpenMP EB，CUDA 架构 70，FP32 偏差存储、FP64 运算。沿用同一基线干净构建的 CPU、生产 CUDA、验证 CUDA 三个 Release 目录，仅最后一套开启钩子。核对原始清单及增量文件，生产构建输入不变。
- 按实际变更执行 `python3 -B Tools/plan_regression.py --base 4329fc5f --explain`。选中 installed、install 和 field-io，另查模型和采样的关联行为。源码树内仅保留脚本及文字记录。独立构建和安装制品分别记录身份，安装会移除构建目录使用的 RUNPATH。
- 当前安装包 `exaflow-linux-x86_64.tar.gz` 的 SHA-256 为 `264a2099e1957a4a2b7e9044112093f0417550cee343f7588c394109926e6fd3`。解压验证 88 个文件，生产前处理和求解器摘要前缀为 `dbb1d4b9406a`、`506c6da3f181`，验证求解器为 `60c7e3306540`。仅本轮内部使用。

## 选测与数值

1. 修复前用三个单测复现八项失败。物理分布读取、Guo 力和 Smagorinsky 文件变更均漏选 AA，绑卡脚本漏选直接调用方，完整清单遗漏科学场专项。现按实际调用补入方管、层级、小球、T61 四组、安装验证与场读写。AA 可用 `--build-for aa` 获取单进程命令。完整项目清单将 T71 默认反射和正系数计算分列，核心模式排除后者。删除检查表中过时的曲面壁面反馈要求，保留退役选项拒绝和普通 EB2 反射约束。
2. 单卡分别执行 `lbm3d_aa_double_buffer_contract Tests/Core/inputs_contract_16` 和 `lbm3d_aa_double_buffer_contract test.core_only=1`。两次到 1000 步均零差异。保留有力、无力奇偶采样，默认组另查正 Cs。T81 检查非对称稀疏海绵和四层布局的 AA 空间。T71 正系数仅核对选测行为，本轮未重跑其完整矩阵。
3. T84 用 `--quick --two-gpu` 检查单层及两层 0～6 步、双卡转单卡恢复。T82 用 `--only probes --only segments --two-gpu` 检查探针分段。混合面 `Tests/FWH/check_p4_mixed.py` 首次因 PATH 缺少 exaflow_fwh_pack 退出 1，保留原日志，加入同候选解包目录的 bin 后原样复跑，通过授权前缀、别名保护与双卡转单卡续算。未改修复协议。
4. 安装、科学场与测试脚本按下列入口复核。CPU、GPU、TEST 为三个构建目录，BUNDLE 为解压后的 exaflow 绝对路径。隔离脚本从独立空目录启动，SRC 指候选源码。

```bash
export PATH="$BUNDLE/bin:$PATH"
bash "$SRC/Tests/Core/installed_delivery.sh" "$BUNDLE"
python3 -B "$SRC/Tests/Core/installed_cases.py" "$BUNDLE/bin/exaflow_preprocess" \
  "$BUNDLE/bin/exaflow" "$BUNDLE/share/exaflow" \
  --reference "$CPU/lbm3d_preprocess_contract" "$GPU/lbm3d_solver_contract"
python3 -B "$SRC/Tests/Core/installed_fields.py" "$BUNDLE"
```

## 科学场回读内存

原校验脚本读完整数据集再复制为 bytes。现在只取完整行，按首维顺序送入同一 SHA-256，目标每批 1 MiB，单行超过时保留整行。空数据集仍计算名称。保留时间窗、字段顺序、有效载荷和每个数据集的字节序。该路径在求解进程退出后执行。

用 h5py 3.12.1、NumPy 1.26.4 在同一主机读同一文件。包含标量、空数组、NaN 和负零、大端宽行、分块向量及 128×256×256 个 FP64 值。旧新、新旧、旧新各用独立进程，逐数据集累计摘要全部相同。下表为该夹具的进程峰值，计入解释器和导入开销。

| 校验方式 | 三轮峰值 RSS，KiB | 中位数，KiB |
|---|---|---|
| 原始 | 182040、182256、182260 | 182256 |
| 分批 | 51072、51072、50624 | 51072 |

峰值中位数下降约 72%。不外推到 GPU 显存、求解吞吐或共享存储带宽。

## 单节点实测结果

| 工程问题 | 结果 | 证据 |
|---|---|---|
| 能否选中关联测试 | 补齐共享分片读取对平面、案例包、局部加密和探针恢复的影响，绑卡变化同时选择 T71 两种配置。工作站 Python 3.10 全部 214 个审查工具测试通过。三个 Release 目录执行增量构建，无须重编，程序摘要不变。 | reviews-complete.log、rebuild.log |
| 空目录运行安装示例 | 10 个模板、外部 FixedSTL、SquareDuctScaling、均匀流 100 → 150 步续算和 RefinedTGV 64³ 改网格复用通过。隔离回放耗时 127.81 秒。 | delivery2.log、delivery2.time |
| 多卡与安装前结果一致性 | 1、2、4 卡下 FixedSTL、NonconvexSTL、RefinedTGV、RefinedSphere3D 分别比对 32、32、16、41 个块，摘要一致。TGV3D 第 10、11 步和 SquareDuct 第 400 步一致。 | cases.log |
| 统计输出连续性 | W2.2 的 H48、H35 和反向初态核对条带振幅符号、采样层 7、4、4 及 5 帧剖面和 4 个统计窗。H32 在 200 步续算至 400 步，每段 704 行剖面。目标值、实测值和壁面单位各 10 个窗，每窗 20 步，时间和行序正确。这里只检查输出结构与时间。 | delivery2/ 预处理和运行日志 |
| 科学场是否扰动求解 | UniformFlow、FixedSTL、Assembly 开关输出前后的状态、探针和适用载荷检查通过。四进程网格测试含三个空分区，通过。 | fields.log、mesh.log |
| 分批校验结果 | FixedSTL 共 31 帧，包括两个切面、体场和表面。双卡旧新脚本分别读构建和安装程序输出，四份摘要均以 189dabb917669b2f 开头。四卡生产与跟踪程序输出摘要均以 4e027a58308714a3 开头。按进程数分组比较，避免行序变化干扰。 | io-old、io-new、io-trace 下的 results.json |
| 写入与空选择 | 四卡、四个文件、31 帧共 496 条记录。首帧后每帧 4,486,528 字节。两个切面各 276 次写入，其中各 138 次空选择。最大关闭时间为 0.749426 ms。只测一轮，不能据此推断扩展效率。 | audit-io.py、audit-io.log |

## CAE 产品路线与阻塞记录

- **P0 工程流程**。本轮完成静止外形求解、采样、归档与恢复的关联回归。原 P0.7 仅覆盖 V23 固定 L 形单体的 32 帧启动数据。V24 尚缺从空目录完成改来流、改测点、双向跨卡及错误输入拒绝的整套同版记录，不沿用旧版签收。
- **P1 物理可信度**。项目暂停该阶段，待负责人恢复并提供同工况独立参考。保留 T28 的 16³ 密度历史偏差，不修改容差。未跑长时 Reτ 5200，短窗不支持载荷、壁压、尾迹或分频带声压精度结论。
- **P2 规模与成本**。本轮没有目标集群和共享存储实测。12 月 15 日 T16 历史前处理摘要前缀 0b581343，与本轮构建 73b2d19d、安装 dbb1d4b9 均不同，无法通过 compare_scaling.py 的同版检查。保留检查。下次性能迭代先用同一 V24 前处理重建两端输入，在同硬件独占窗口按原 UCX 配置交错三轮，保留 128 参考及 256、512 测量，按原 10 步预热和 20 步计时。此次无生产热路径修改，不给出加速比。
- **P3 工程应用**。缺独立复现和不确定度评估，暂不能按测点和频带给真实外形排序。正式定版及全量回归待单独启动。release-inventory.json 只记录选测清单。

## 证据与清理

工作树同级目录 `stabilization-4329fc5f` 保存最终输入清单、选测结果和 `evidence.tgz`。证据包 SHA-256 为 `a2df189b98e143790368227ea37c14ed69178ec80c10ee815b6077c08f64365a`。保留首次失败与复跑日志，最终结果以 reviews-complete、mixed-retry 和 delivery2 为准。工作站与本地校验一致后，清理本轮临时源码副本、展开包、测试场和重复日志。工作站本轮目录从 2,911,180 KiB 降至 395,540 KiB，保留内部安装包和证据。基线构建与原始归档保留。
