# TGV、周期方管与固定分层小球测试

生产入口 `exaflow_preprocess` 和 `exaflow` 读取用户配置。需要原生参数时使用构建目录中的[测试入口](../../Tools/regression_selection.md#开发测试入口)。[测试参数解析器](../../Tests/Core/ContractInput.cpp)把 `--config` 交给生产解析器，也接受 T15 等测试的直接赋值。临时四分量初始场案例包在测试结束后删除。

二阶平衡态构建的 TGV 混合精度 DNS 精度已验收，不作为日常回归门槛。当前三阶平衡态构建须重验物理判据。

## 常规门槛

T00 只串行调度已有脚本，现按选测计划直接执行每项一次。原默认组合为 T08 和 T15，三类边界组合另含 T14 和 T61 混合缓冲。下列命令保留原完整窗口和入口，须已分配四卡。准备新目录 `OUT`、候选标识 `CANDIDATE` 和对应的 CPU 前处理、CUDA 测试钩子构建。按命中项选用，保留各项输出及统一的命令与退出码记录。双端对照另见[后端选测](../../Tools/regression_selection.md#计算后端选测)。

```bash
set -eu
mkdir "${OUT:?}"
prep="$CPU/lbm3d_preprocess_contract"
solver="$TEST/lbm3d_solver_contract"
run_case() {
    python3 -B Tools/time_regression.py --candidate "${CANDIDATE:?}" \
        --log "$OUT/jobs.jsonl" --stage test --label "$1" -- python3 -B "${@:2}"
}
run_case 08 Benchmarks/TGV3D/T08_gpu_smoke.py "$solver" "$OUT/smoke" --preprocess "$prep"
run_case 15 Benchmarks/TGV3D/T15_case_package.py "$prep" "$solver" "$OUT/package"
run_case 14 Benchmarks/SquareDuct/T14_square_duct.py "$solver" "$OUT/duct" --preprocess "$prep"
run_case 61-mixed-sponge Benchmarks/RefinedSphere3D/T61_side_far_field_sphere.py \
    "$prep" "$TEST/lbm3d_refined_surfel_contract" "$OUT/sphere" --mixed-sponge --solver "$solver"
```

TGV 全周期，方管为 y 向周期体积力驱动，入口和出口由分层小球覆盖。单卡容量仍用 T02／T03，[T16 强弱扩展](../SquareDuctScaling/README.md)独立运行。

| 脚本 | 用途 | 判据 |
| --- | --- | --- |
| `T08_gpu_smoke.py` | 64³，开发 `--quick` 取 0／2／3 步，定版默认取 0／10／11 步，覆盖 1／2／4 卡 | 密度与分布函数为正、质量与动能合理、23 项摘要跨卡一致 |
| `T15_case_package.py` | 1／2 rank 前处理，1／2／3／4 卡按本次 MPI 作业自动分配块并读取 | 第 0／2 步的 19 分量有效区字节完全一致；包内不保存 rank 映射，非法单位、缺少黏度、不完整包及 Header 或 Complete 尾随记录被拒绝 |
| `T11_mpi_bitwise.py` | 128³、10／11 步 1／2／3／4 卡；3 卡采用非整除块分配 | 每个有效格点 19 个 FP32 存储值逐字节一致，并核对实际块归属 |
| `lbm3d_aa_double_buffer_contract` | 8³ 非均匀全周期初态，单卡推进 1000 步 | 独立生成初态并计算 BGK 双缓冲参考；第 0／1／2／10／100／1000 步的 19 个存储分量逐位一致 |
| `Tests/Core/T18_halo_exchange.py` | 16³、1／2／3／4 rank，含 18 块非均匀分区、三进程 15×16 斜向交换段跨线程组、1／2／5 条 GPU 流、空 rank 和仅本地交换 | 正向面／棱 ghost 值与源格一致，rank 0 本地及收发值数恰为跨块所需，AA 反向写回数量及存储值一致；D3Q19 不使用三轴角点 |
| `T61_side_far_field_sphere.py --mixed-sponge` | V25 小球混合侧面与六面缓冲 | 0／1／2／10 粗步，1／2／4 卡四层 19 分量逐位一致 |
| `T14_square_duct.py` | 方管解析剖面与 MPI 壁面组合 | 16／32／64 网格误差小于 2%，相邻收敛阶至少 1.5，1／2／4 卡一致 |
| `T02_capacity_gate.py`、`T03_single_gpu_limit.py` | 单卡容量 | 10 步试算与独立的至少 100 步长算；标量健康检查与峰值显存 |

2026-12-06 的 [T11 质数 rank 记录](t11_prime_rank_20261206.json)使用 64 个 32³ 网格块，3 rank 实际分得 22／21／21 块。第 10／11 步的 159,383,552 字节有效区分布函数分别与 1／2／4 rank 逐字节一致。

AA 双缓冲合同需显式构建 `lbm3d_aa_double_buffer_contract` 后在单张 GPU 上运行。参考实现独立计算初始平衡态、FP32 偏差编码、宏观矩和 BGK 碰撞，再按规范方向双缓冲流移；它仍与求解器共用 D3Q19 速度集，不能代替 TGV 或方管的物理验收。2026-12-07 工作站运行至 1000 步，上表六个检查点均为 0 个逐位差异；同一目标经 CUDA Compute Sanitizer `memcheck` 检查报告 0 个设备内存错误。二进制和日志哈希见[独立参考记录](../../Tests/Core/aa_double_buffer_independent_20261207.json)；[原参考记录](../../Tests/Core/aa_double_buffer_20261207.json)保留历史测试口径。

```sh
python3 -B Tools/incremental_build.py "$GPU" lbm3d_aa_double_buffer_contract
"$GPU/lbm3d_aa_double_buffer_contract" amrex.the_arena_init_size=0
```

2026-12-03 在单张 GPU 上用 `max_step=0`、`amrex.the_arena_init_size=0` 和 `/usr/bin/time -f %M` 测得启动进程峰值主机 RSS：128³ 为 662,340 KiB，256³ 为 1,121,036 KiB；差值 448 MiB，恰好等于四分量 FP64 初态从 128³ 增至 256³ 的理论增量。前处理两个规模均约 572,820 KiB。临时案例包已删除；该测试只评估启动主机内存，不代表显存容量或推进性能。当前保留 rank 本地四分量初态读取，再逐块转换到 GPU；若目标节点内存不足，再评估按块流式读取。

影响初始化、AA、Halo 或案例包 I/O 时，运行 `T08` 与 `T15`；AA 碰撞／流移内核或奇偶存储映射修改另运行 1000 步双缓冲合同；Halo 计划或交换修改另用 `T18` 直接检查面／棱读写，影响 MPI 写入顺序时增加 `T11`。`T15`、`T11`、`T09` 和 SquareDuctScaling 的固定步窗计时需要 `-DLBM_ENABLE_TEST_HOOKS=ON` 的验证构建；生产构建默认关闭测试钩子。壁面和体积力修改另运行 [方管 T14](../SquareDuct/README.md)。运行控制与 AA 槽位奇偶映射由 `Tests/Core/T10_lifecycle_contract.py` 检查，壁面内部契约由 `T13_wall_boundary.py` 检查；它们是显式构建的核心单元测试目标，不属于案例程序。脚本的 CPU 单元测试命令为 `python3 -m unittest discover -s Benchmarks/TGV3D -p 'T*_unit.py'`。

## 单卡容量

```sh
python3 Benchmarks/TGV3D/T03_single_gpu_limit.py \
  build/lbm3d/lbm3d_solver_contract Benchmarks/TGV3D /path/to/new-capacity-run \
  --preprocess build-preprocess-cpu/lbm3d_preprocess_contract \
  --min-n 576 --max-n 600 --step-n 8 --steps 100 \
  --max-grid-size 64
```

容量脚本默认设置 `amrex.the_arena_init_size=0`，只关闭初始预申请，运行时 Arena 仍按需分配。容量测试只请求在线标量，不做最终 23 项整场摘要。容量结果只界定给定网格、分块、步数、设备与内存占用。2026-11-30 工作站的已验收上限如下，原始记录见 [容量数据](capacity_limits_20261130.json)：

| 存储 | `max_grid_size` | 最大通过规模 | 峰值显存 | 下一档 |
| --- | ---: | ---: | ---: | --- |
| FP64 | 64 | 576³ | 30,979 MiB | 584³ OOM |
| FP64 | 128 | 592³ | 32,117 MiB | 600³ OOM |
| FP32 偏差／FP64 运算 | 64 | 720³ | 31,263 MiB | 728³ OOM |
| FP32 偏差／FP64 运算 | 128 | 744³ | 31,897 MiB | 752³ OOM |

2026-12-06 对当前混合存储构建补测了单卡 512³、`max_grid_size=64`、Arena 初始量 0、100 步的[显存记录](memory_n512_20261206.json)。有效区 19 分量需 9,728 MiB；计入每块一层 ghost 后，分布函数理论分配为 10,668.8 MiB。`nvidia-smi` 相对运行前基线采得峰值增加 11,630 MiB，即约 90.86 B／有效格点，比 ghost 分布函数多 961.2 MiB；其中包含 CUDA／AMReX 运行开销及暂存，0.2 秒采样无法精确拆分各项。100 步标量健康检查通过。此结果是单卡内存核对，不包含多 rank 的 MPI 暂存峰值。

## 历史验收

P1 FP64 的冻结标量与紧凑字段记录在 [reference_p1_fp64.json](reference_p1_fp64.json)，当时的矩阵配置保存在 [test_config.json](test_config.json)。旧版直接案例入口与其测试驱动已从当前构建删除；需要原样复现 P1 时检出记录中的历史提交。当前求解器的历史混合精度专项脚本 `T07_dns_re1600.py` 与 `T09_128_bitwise.py` 已改为调用前处理和通用求解器，日常测试不运行它们。

`inputs_dns_re1600_128/256/512` 的文件哈希是历史验收的一部分，因此原件保持不变。其中的 `lbm3d.mass_check_interval` 和 `lbm3d.tgv_metrics_interval` 已不被现行求解器读取；专项脚本运行时会显式设置 `lbm3d.metrics_interval`。手工运行这些输入时，也应在求解器命令行显式设置现行诊断参数，不能把旧两项视为已启用的检查。

Re=1600 全周期 TGV 已与公开的 [512³ 谱方法 DNS 表](https://cfd.ku.edu/hiocfd/spectral_Re1600_512.gdiag)比较。128³／256³／512³ 的动能相对 RMS 分别为 0.490%／0.244%／0.0216%；耗散 RMS 占 DNS 峰值分别为 2.029%／1.213%／0.2245%。完整输入、标量误差、日志哈希与判据见 [DNS 验收记录](dns_re1600_mixed_20261130.json)，线图见 [PNG](dns_re1600_mixed_20261130.png) 和 [PDF](dns_re1600_mixed_20261130.pdf)。该结果只覆盖记录中的 TGV 工况。

早期通信重叠、GPU-aware MPI 和旧 TGV 扩展实验未成为当前验收门槛，其逐次运行 JSON 已从现行树移除，可从 Git 提交 `a89dafd` 查看。当前代码保持 `HaloExchange::Begin/Finish`；现行强弱扩展记录见 [SquareDuctScaling](../SquareDuctScaling/README.md)。历史结果对应当时的源码和环境，不代表新构建的测试结果。
