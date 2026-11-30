# TGV3D 测试

当前例行精度入口是 `T09_128_bitwise.py`：将默认混合精度构建的 128³ TGV 有效区存储字节与已通过公开 DNS 验收的基线逐字节比较。`T07_dns_re1600.py` 保留用于结果变化后的完整物理精度验收。`T00_tgv_suite.py`（版本 1.3）及 `T01_large_precision.py` 保留供 FP64 P1 历史验收复现，不属于当前例行门槛；不再运行两种存储精度的对照。

## GPU 工作站两级门槛

**一级：短程回归。** 初始化、AA、Halo 或分布函数诊断代码改动时，在 V100 工作站运行 `T08_gpu_smoke.py`。专用输入把 64³ 切成 8 个网格块，检查单卡初始化 0 步，以及 10、11 步的 1／2／4 卡计算：FP64 运算、FP32 偏差存储、有限性、正性、质量漂移 ≤`1e-8`、能量衰减，以及 23 个紧凑字段在不同 MPI 分区下的位置哈希一致、统计量差 ≤`1e-9`。缺少任一运行或检查失败均不放行。

```sh
python3 Benchmarks/TGV3D/T08_gpu_smoke.py \
  /path/to/mixed/lbm3d_tgv3d_summary /path/to/new-smoke-run \
  --mpi-options '--mca pml ucx --mca pml_ucx_tls any --mca btl ^uct'
```

**二级：128³ 全场逐字节比较。** 初始化映射、数值核心、分布函数存储或通信改动运行 `T09_128_bitwise.py` 至无量纲时间 10。专用目标依固定顺序把每个有效格点的 19 个 FP32 存储值送入进程管道。脚本先核对[已验收基线](reference_tgv128_bits_20261130.json)的字节流 SHA-256，再把候选字节流与内存中的基线逐字节比较；只保存摘要和日志，不向磁盘写全场。全部相同即可通过当前 D3Q19/BGK/AA、全周期 TGV 的例行精度门槛。基线输入、精度编译选项和单卡分块必须保持一致。基线二进制若未保存，可从记录的源码提交重建；二进制哈希可能因构建路径不同而变化，字节流摘要仍须匹配。

```sh
cmake --build /path/to/mixed-build --target lbm3d_tgv3d_bits
python3 Benchmarks/TGV3D/T09_128_bitwise.py \
  /path/to/mixed-build/lbm3d_tgv3d_bits /path/to/new-bitwise-run \
  --baseline-binary /path/to/accepted/lbm3d_tgv3d_bits
```

若逐字节结果不同，先检查改动与环境；数值变化确属预期时，按下节的 `T07_dns_re1600.py` 在 128³／256³／512³ 上重新进行公开 DNS 验收。512³ 可用 4 卡 MPI 独立运行，再把三份日志交给 `T07` 复核。新物理问题或新边界条件须专项验收。仅文档或格式改动不要求 GPU 重跑。两级门槛都不写全场文件。

该字节级门槛已在 V100 工作站验证，159,383,552 字节逐字节相同；环境、二进制哈希和日志校验值见 [字节级门槛验证记录](bitwise_gate_validation_20261130.json)。

**生命周期契约：** 修改求解器初始化接口时，构建 `lbm3d_lifecycle_contract` 并运行 `T10_lifecycle_contract.py`。它分别确认未初始化推进、重复运行、漏调 `Fill()` 和重复 `Fill()` 均以明确错误退出；使用 16³、0 步输入，只保存日志、AMReX 错误回溯和结果摘要。

```sh
cmake --build /path/to/mixed-build --target lbm3d_lifecycle_contract
python3 Benchmarks/TGV3D/T10_lifecycle_contract.py \
  /path/to/mixed-build/lbm3d_lifecycle_contract /path/to/new-contract-run
```

本轮架构整理的契约测试、T08 和 T09 均已在 V100 工作站通过；T08 的在线指标及 23 项字段摘要与整理前一致。配置和报告哈希见[架构整理验证记录](architecture_validation_20261130.json)。

Halo 固定计划、TGV 诊断及案例构建目标整理后，T08 的指标、字段摘要和界面发送计数与整理前一致，T09 的 128³ 分布函数逐字节一致；记录见[代码结构验证](structure_validation_20261130.json)。

初始化接口重构后的两级实测均通过，配置、哈希及与改动前在线指标的逐行对照见 [2026-11-30 验证记录](initialization_validation_20261130.json)。

物理分布函数只读接口改动仅涉及诊断解释，按一级门槛复测；七组运行的在线指标和紧凑字段均与改动前完全一致，见 [读取接口验证记录](physical_reader_validation_20261130.json)。碰撞、流移、存储编码和通信未改动，本次未重跑二级 DNS。

`Problem` 案例接口整理后，两级门槛均在 GPU 工作站重新运行；三档 DNS 的在线指标与紧凑摘要和整理前逐行一致，周期边界与非周期 AMReX 输入不一致时能给出明确错误。配置、判据及哈希见 [案例接口验证记录](problem_interface_validation_20261130.json)。

## 当前混合精度 DNS 验收

输入为全周期 `[0,2π]^3`、`L=1`、`U₀=0.04`、`ν=2.5×10⁻⁵`、`Re=1600`、`Ma≈0.0693`；128³、256³ 和 512³ 都运行到 `tU₀/L≈10`。公开参考为[高阶 CFD 工作坊的 TGV 说明](https://cfd.ku.edu/hiocfd/case_c3.5.pdf)及其 [512³ 谱方法 DNS 表](https://cfd.ku.edu/hiocfd/spectral_Re1600_512.gdiag)（SHA256 `60bfeaee2dd32de1b9e7171c70cf3774b6053d82a785d526c055547a0757017a`）。

将 DNS 表线性插值到求解器采样时刻，与在线动能 `〈ρu²/2〉/U₀²` 比较；耗散率用相邻在线动能的中心差分 `−dE/d(tU₀/L)` 估计。下列是本项目选定的**常规工程精度门槛**，不是参考数据发布者给出的验收标准：各网格动能逐采样点相对误差的 RMS ≤5%，耗散率误差的 RMS ≤DNS 峰值的 10%，耗散峰值幅值相对误差 ≤10%，峰值时间误差 ≤0.5；平均密度偏离 1 ≤`1e-8`、分布函数和密度为正、无非有限值，且动能和耗散 RMS 误差依次从 128³ 到 256³、512³ 下降。

2026-11-30 在 V100-SXM2-32GB、CUDA/MPI、AMReX 26.11 上的结果如下：128³、256³ 使用单卡，512³ 使用四卡 MPI。完整输入、哈希、并行配置、判据与标量结果在 [DNS 验收记录](dns_re1600_mixed_20261130.json)。

| 网格 | 步数 | 动能相对 RMS | 耗散 RMS／DNS 峰值 | 峰值幅值误差 | 峰值时间误差 | 最大质量漂移 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128³ | 5093 | 0.490% | 2.029% | 3.787% | 0.2584 | `1.73e-10` |
| 256³ | 10186 | 0.244% | 1.213% | 2.318% | 0.0361 | `2.63e-11` |
| 512³ | 20372 | 0.0216% | 0.2245% | 0.0126% | 0.0361 | `7.45e-12` |

三档均通过全部检查，且两项 RMS 误差随网格加密连续下降。256³ 和 512³ 的在线诊断间隔均约为 0.049 无量纲时间，因此峰值时间落在同一采样点。512³ 在前 1000 步的单卡与四卡平均动能最大差为 `2.8e-20`。此验收覆盖 Re=1600、低 Ma、全周期 TGV 至无量纲时间 10 的全局标量；它不替代其他物理问题或更长时间的专项验证。P1 冻结 FP64 严格逐场判据保持原貌，与本次 DNS 工程门槛分开记录。

![Re=1600 TGV 的动能、耗散率和动能相对误差线图](dns_re1600_mixed_20261130.png)

可打印版本见 [PDF 线图](dns_re1600_mixed_20261130.pdf)。图中 DNS 为公开 512³ 谱方法结果，LBM 曲线来自本轮 128³、256³ 和 512³ 混合精度日志；耗散率由在线动能中心差分计算。

```sh
python3 Benchmarks/TGV3D/T07_dns_re1600.py \
  --binary /path/to/mixed/lbm3d_tgv3d_summary \
  --run-root /path/to/new-dns-run
```

脚本下载并核对公开 DNS 表的 SHA256，只保存求解器日志与紧凑 JSON 报告；也可用 `--reference` 指向已下载的表。重新分析已有日志时改用 `--log-128`、`--log-256`、`--log-512` 和 `--run-root`。新构建应核对 CMake 缓存中的 `LBM_DISTRIBUTION_FP32=ON`。

复绘线图时运行 `plot_dns_re1600.py`，传入 `--reference`、三档 `--log-*` 与 `--output-prefix`；脚本会输出 PNG 和 PDF。

## 历史 FP64 矩阵

`T00_tgv_suite.py` 的冻结矩阵在 [test_config.json](test_config.json)。历史复现须在独立构建目录显式配置 `-DLBM_DISTRIBUTION_FP32=OFF`；入口会拒绝混合精度构建。它保存计划、环境、结果和日志；`not_run` 不算通过。

## 统一入口与判据

```sh
python3 Benchmarks/TGV3D/T00_tgv_suite.py --mode quick \
  --summary-binary /path/to/lbm3d_tgv3d_summary \
  --mpirun mpirun \
  --mpi-options '--mca pml ucx --mca pml_ucx_tls any --mca btl ^uct' \
  --rank-wrapper Benchmarks/TGV3D/rank_gpu.py \
  --run-root /path/to/new-run-dir
```

完整模式改为 `--mode full`，并增加独立 `LBM_TIMING=ON` 构建的 `--timing-binary /path/to/lbm3d`。需要重建时传 `--summary-build-dir`、`--timing-build-dir`；`--only CHECK` 可复跑单项，`--plan-only` 不占用 GPU。每轮使用新的运行目录。

| 检查 | 快速 | 完整 | 主要判据 |
| --- | --- | --- | --- |
| 构建、64³/128³ 精度、1/2/4 卡紧凑场 | 是 | 是 | 冻结 P1 标量和 23 分量摘要；偶步 10、奇步 11 的位置指纹一致、数值差 ≤ `1e-9` |
| 固定 536³ 容量、256³ 稳定性 | — | 是 | 容量 10 步预检与 ≥100 步；稳定性 ≥600 秒；质量、正性、有限性与无全场输出 |
| 512³ 强扩展、每卡 512³ 弱扩展 | — | 是 | 1/2/4 卡各三轮；预热 100 步后只计 500 步推进；双/四卡强、弱效率均严格 >85% |

历史完整矩阵适用于 4×V100 32 GB。计时不含初始化和 I/O；缺少 GPU、MPI 或二进制时标为 `not_run`。测试不写 plotfile、checkpoint、HDF5 或 ADIOS 全场文件。精度参考为 [P1 冻结数据](reference_p1_fp64.json)；紧凑位置指纹不等于逐格逐位证明。代码提交前的审查门槛见 [AGENTS.md](../../AGENTS.md)。

专项脚本：`T01_large_precision.py` 为历史 FP64 512³ 在线检查；`T02_capacity_gate.py` 验证固定容量；`T03_single_gpu_limit.py` 搜索单卡容量边界；`T04_strong_scaling.py`、`T05_weak_scaling.py`、`T06_scaling_efficiency.py` 检查扩展；`T07_dns_re1600.py` 用于完整 DNS 验收，`T09_128_bitwise.py` 用于当前混合精度例行精度门槛，`T10_lifecycle_contract.py` 检查初始化契约。单元测试运行 `python3 -m unittest discover -s Benchmarks/TGV3D -p 'T*_unit.py'`。

## 单卡容量边界

```sh
python3 Benchmarks/TGV3D/T03_single_gpu_limit.py \
  /path/to/lbm3d_tgv3d_summary Benchmarks/TGV3D /path/to/new-capacity-run \
  --min-n 576 --max-n 600 --step-n 8 --steps 100 --gpu-index 0 \
  --arena-init-size 0 --max-grid-size 64
```

最大容量搜索将 AMReX Arena 的**初始**预申请设为 0，运行时仍按需分配；本机 AMReX 26.11 默认初始预申请约 75% GPU 显存。`T02` 和 `T03` 默认按混合精度的 `--f-bytes 4` 检查；FP64 构建须显式传 `--f-bytes 8`。`max_grid_size=128` 是单独标记的容量配置，默认仍为 64。每档先跑 10 步，再以新进程跑 100 步；结果只界定给定配置和边长步长下的最大已验证规模。

2026-11-30 的 1 进程、单卡 V100-SXM2-32GB 测试（`blocking_factor=8`，边长每档增加 8）：

| 存储 | `max_grid_size` | 最大通过规模 | 格点数 | 峰值显存 | 下一档 |
| --- | ---: | ---: | ---: | ---: | --- |
| FP64 | 64 | 576³ | 191,102,976 | 30,979 MiB | 584³，OOM |
| FP64 | 128 | 592³ | 207,474,688 | 32,117 MiB | 600³，OOM |
| FP32 偏差／FP64 运算 | 64 | 720³ | 373,248,000 | 31,263 MiB | 728³，OOM |
| FP32 偏差／FP64 运算 | 128 | 744³ | 411,830,784 | 31,897 MiB | 752³，OOM |

四个通过规模都完成独立的 10 步和 100 步运行，并通过质量、正性、有限性和在线诊断；下一档均在初始化分配时 OOM。二进制哈希、GPU、标量结果与日志校验值保存在 [capacity_limits_20261130.json](capacity_limits_20261130.json)。`max_grid_size=128` 的单步性能尚未对照。
