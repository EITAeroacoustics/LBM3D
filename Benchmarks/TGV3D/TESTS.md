# TGV3D 持续测试入口（T-01/T-02）

版本 1.1 的统一入口是 `run_tests.py`，冻结配置在 `test_config.json`。当前只测试三维 CUDA、D3Q19、AA 存储的 TGV。每次先写 `plan.json` 和环境快照，随后执行可用项目，保存 `result.json`、`report.md`、各案例日志，以及运行目录同级的 `history.json`。状态只用 `passed`、`failed`、`not_run`；只要有失败，整轮为失败；有未运行项，整轮不能通过。

## 构建和调用

摘要程序来自普通构建的 `lbm3d_tgv3d_summary`；计时程序来自单独的 `LBM_TIMING=ON` 构建的 `lbm3d`。P1 双精度摘要程序由独立的 P1 构建提供。默认核实目标文件名、可执行权限和 SHA-256；这仅证明测试所用二进制的身份，**不能单靠哈希证明它来自记录的源码提交**。需要在测试入口内重建时显式传 `--summary-build-dir`、`--timing-build-dir`，必要时用 `--cmake` 指定 CMake 3.25 以上的程序。有 CMake 缓存时记录其配置；计时构建由运行日志中的同步 500 步计时标记最终核实。构建后再次记录二进制哈希。

```sh
python3 Benchmarks/TGV3D/run_tests.py \
  --mode quick \
  --summary-binary /path/to/summary-build/lbm3d_tgv3d_summary \
  --mpirun mpirun \
  --mpi-options '--mca pml ucx --mca pml_ucx_tls any --mca btl ^uct' \
  --rank-wrapper Benchmarks/TGV3D/rank_gpu.py \
  --run-root /path/to/test-runs/quick-001
```

```sh
python3 Benchmarks/TGV3D/run_tests.py \
  --mode full \
  --summary-binary /path/to/summary-build/lbm3d_tgv3d_summary \
  --baseline-summary-binary /path/to/p1-build/lbm3d_tgv3d_summary \
  --timing-binary /path/to/timing-build/lbm3d \
  --mpirun mpirun \
  --mpi-options '--mca pml ucx --mca pml_ucx_tls any --mca btl ^uct' \
  --rank-wrapper Benchmarks/TGV3D/rank_gpu.py \
  --run-root /path/to/test-runs/full-001
```

每轮使用**新的**运行目录。`--plan-only` 只生成计划与 `not_run` 报告，不调用 GPU。`--only CHECK` 可单独复跑失败项目；独立复跑的其余项目仍为 `not_run`，因此不能把它当作完整验收。扩展效率依赖本轮强弱扩展结果，需以完整模式复跑。`report.md` 保存逐项复跑命令，须为复跑指定尚不存在的目录。若 MPI 在 `MPI_Init` 前初始化 CUDA，按工作站设置使用 `rank_gpu.py`。GPU 映射固定为 1 卡 `0`、2 卡 `0,2`、4 卡 `0,1,2,3`；并记录拓扑、驱动、`nvcc`、MPI、CMake 缓存、输入及二进制 SHA-256。

复跑时沿用 `environment.json` 记录的 `PATH`、`LD_LIBRARY_PATH` 和 `UCX_TLS`，以确保加载同一套 MPI/UCX 动态库。测试入口还会在结束时复核源码状态与输入文件哈希。

## 冻结测试矩阵

| 项目 | 快速 | 完整 | 判据 |
| --- | --- | --- | --- |
| TGV 摘要构建 | 是 | 是 | 已有二进制哈希可核实；显式请求重建时 CMake 目标成功 |
| TGV 计时构建 | — | 是 | 独立计时二进制哈希及 500 步同步计时标记；显式请求重建时 CMake 目标成功 |
| 64³/128³ 在线精度 | 是 | 是 | 物理时间 0/32/64、P1 九项物理判据、P1 标量参考、23 分量有限且正性；FP64 严格判据 |
| 1/2/4 卡紧凑场一致 | 是 | 是 | 128³ 的 10 与 11 步；位置指纹一致，数值统计差不大于 `1e-9`，方向性 halo 有效 |
| P1 双精度完整对照 | — | 是 | 复用 `check_precision_no_fields.py`，对独立 P1 构建执行同一组检查点并比对全部 23 分量统计 |
| 536³ 单卡容量 | — | 是 | 10 步预检与独立的至少 100 步推进；>1.5 亿格点，记录峰值显存、arena、在线质量/动能/正性/有限性 |
| 1/2/4 卡强弱扩展 | — | 是 | 强扩展固定全域 512³；弱扩展固定每卡 512³，1/2/4 卡总格点数分别为 512³、512×512×1024、512×1024×1024。同一计时二进制，前 100 步预热、后 500 步只计 `AdvanceOneStep()`；计时窗口内无初始化、质量归约和日志输出，各配置三轮交错；末步质量、halo、退出和无全场输出完整 |
| 扩展效率 | — | 是 | 强 `T1/(N×TN)`、弱 `T1/TN`；双卡和四卡四项均**严格大于 85%** |
| 稳定性 | — | 是 | 单卡 256³ 持续至少 600 秒，在线检查质量、动能、正性和非有限值；CLI 可增加时长并记录 |

完整硬件验收适用于工作站的 4 张 V100 32 GB，且本入口只验收 FP64 AA 路线。缺少所需 GPU、二进制、P1 对照或 MPI 时相关项为 `not_run`；GPU 初始占用超过配置上限时也不启动。FP32 历史筛选仍由独立脚本与报告记录，不进入本轮验收。容量与扩展结果仅在目标硬件上给出正式判定。效率分母只取**本轮同一计时二进制、512³ 规模**的单卡中位步时。所传 P1 摘要二进制的 SHA-256 会记录，但其与 P1 提交的源码关系仍标为未核实。

当前 512³ 扩展矩阵只用于单层全周期 FP64 AA 流体性能；64³/128³ 数值精度、128³ 奇偶步多卡一致性和 536³ 单卡容量仍按各自冻结规模执行。先前 256³ 强扩展与每卡 256³ 弱扩展的实测结果保留在 [P2 TGV 验收记录](../../Reports/TGV/p2-tgv-acceptance-20261123.md)，不作为新矩阵的效率分母。

512³ 的补充物理检查使用 `check_large_precision.py SUMMARY_BINARY inputs_strong_512 NEW_RUN_ROOT --gpu 0`。它在物理时间 0、32、64 检查质量、动能、正性和有限性，并以冻结的 128³ 动能作 1% 网格一致性参考；该参考不是解析真值。脚本仅保存在线标量、23 分量摘要、日志和 JSON，不写全场。

当前求解器没有全场写盘路径；测试仍检查没有 plotfile、checkpoint、HDF5 或 ADIOS 全场文件。独立 P1 基线对照仅对历史基线程序覆盖 `amr.plot_int=-1`、`amr.chk_int=-1`。P1 历史全场验收记录保存在 `Reports/P1/`；当前测试入口不运行旧写盘脚本。紧凑位置指纹可检出多数值差异，但不等同于保存整个流场后逐格逐位比较。
