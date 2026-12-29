# SquareDuctScaling：方管并行扩展案例

本案例仅测试强、弱并行扩展效率，不设物理精度判据。它复用 [SquareDuct](../SquareDuct/README.md) 的初始条件、边界和均匀体积力定义，前处理使用 `case.type = square_duct`，求解使用 `run.benchmark = t16`。

**验收范围**　T16 保留 128、256、512 三档测试。128 档双卡、四卡的强弱扩展效率仅供参考，不参与验收或定版判定。并行效率验收采用 256、512 档。三档均保留原始计时、分区核查和运行失败检查。

## 免编译运行

打包者在已有 CPU、生产 CUDA 的 Runtime 安装根目录下追加 `cmake --install build-hooks --component Verification --prefix "$EXAFLOW_ROOT"`。验证程序位于 verification/bin，生产程序保持关闭测试钩子。用户复制[单卡模板](../../Examples/SquareDuctScaling/)即可运行。每档矩阵在 strong 和 weak 下分别保留 inputs-1gpu、inputs-2gpu、inputs-4gpu。复制一对输入到空目录，在该目录按模板命令先生成 package，再用对应数量的 MPI 进程运行验证程序，每进程绑定一块 GPU。完整脚本记录命令与退出码，求解器只接收 `--config run.inputs`，不追加原生参数。

## 启动与资源分配

默认对 1／2／4 进程分别调用 `mpirun -n P`，继承作业环境和 `CUDA_VISIBLE_DEVICES`。MPI 和调度器负责进程放置，AMReX 在可见设备中选卡。每个求解进程须独占一张 GPU。CPU 前处理每个进程使用一个 OpenMP 线程。集群运行时只启动一份 T16 脚本，工作目录和程序路径须对所有节点可见。

`--launch-config FILE` 读取独立的 JSON 配置。可指定启动器 `mpirun`、公共选项 `mpi_options` 和按进程数追加的 `rank_options`。启动器须支持 `-n P`。命令行的 `--mpirun` 和 `--mpi-options` 优先，前处理与求解共用这些参数。按任务分配 GPU 的集群应由调度器设置设备可见性。

当前双 NUMA、4 × V100-SXM2 32 GB 工作站的正式配置为 [workstation.json](workstation.json)。Open MPI 显式选择 UCX PML，统一传入 `--mca pml ucx --mca pml_ucx_tls any --mca btl ^uct`。前处理和求解共用 MPI 选项。单卡用 GPU 0，双卡用 0/2，每个 NUMA 域一个 rank。四卡用 0/1/2/3，每个 NUMA 域两个 rank。求解时按 Open MPI 本地 rank 绑卡。父进程或 MPI 子进程已有设备掩码时拒绝覆盖。UCX 处理主机缓冲区间的 MPI 通信，求解器仍用锁页主机暂存。

验证程序在计时前报告 MPI 主机名和实际 CUDA 设备 UUID。每种模式的 `device_placement` 按进程数保存，列表下标为 rank。设备重复、缺失或同档重复运行中映射变化都会使本轮失败。报告中的 `gpu_maps` 只表示显式请求，默认是空对象。设备 UUID 能识别本作业内的重复选卡，无法排除其他作业同时使用设备。

## 工作站正式计时

[V24 工作站基线](../../Tests/Reviews/v24_4329fc5f/README.md)包含 128、256、512 三档。对照使用同一安装版前处理器。若程序摘要变化，先用同一新前处理器重建两端输入并重测，不能与[原核心基线](../../Tests/Reviews/exaflow_core_20261215/README.md)直接混比。以下命令从源码仓库根目录执行，使用已安装的验证程序。先确认四卡独占，使用没有预设 CUDA_VISIBLE_DEVICES 的工作站环境并启动全程监测，设置 `T16_EVIDENCE` 指向本轮监测记录。没有独占证据时省略两项独占声明，仅做诊断。

```bash
bench=Benchmarks/SquareDuctScaling
baseline=Tests/Reviews/v24_4329fc5f
tool="$EXAFLOW_ROOT/verification/bin/exaflow_verify.py"
for n in 128 256 512; do
    out="t16-ucx-$n"
    python3 "$tool" "$out" --case scaling --grid "$n" --repeats 3 \
        --launch-config "$bench/workstation.json" \
        --resource-isolation exclusive --isolation-evidence "${T16_EVIDENCE:?}" || exit 1
    python3 "$bench/compare_scaling.py" --workstation \
        "$baseline/$n.json" "$out/scaling/result.json" || exit 1
done
```

每次使用新的输出目录。`--workstation` 检查两份报告均符合当前配置，强弱扩展来自同一档，单卡及双卡的物理设备与四卡中的指定 GPU 一致，并回读候选目录的命令、输入与日志。基线目录保留已核验的紧凑报告。另加 `--verify-files` 时，基线也须使用包含原始日志的完整目录。对照结束后还要核验独占监测、程序摘要和依赖。未通过时保留原始证据，不自动退回其他 MPI 参数。

通用入口省略 `--launch-config` 时仍尊重调度器。仅比较 MPI 参数时，用同一构建和绑卡配置运行 T16，默认 MPI 组在基础脚本上显式加 `--mpi-options=""`，按下文使用 `--compare-mpi`。此类对照与正式版本对照分开。

### 分区与绑核诊断

新运行采用求解器默认的 AMReX `weighted_sfc`，历史报告缺少映射名称时按 `automatic` 回读。版本比较仍须核对实际 y 向分段、每卡工作量和物理设备。不同分区策略恰好产生相同归属时，才可按同一分区比较。

Linux 单机诊断可复制本机启动配置，保留 `gpu_maps` 并增加 `"bind_local_core": true`。共用的 `rank_gpu.py` 先按 MPI 本地进程号选卡，再通过 CUDA PCI 地址和 Linux sysfs 取本地 CPU 列表，与当前进程允许的 CPU 取交集，按物理核分配。无需写死设备编号或核号。设备拓扑不可用、本地 CPU 不足导致同核冲突、或连续运行实际绑定变化时，检查失败。原工作站配置和调度器绑定默认不变。启用此项的报告不参加 `--workstation` 验收，两端绑核设置须相同。

## 计时与文件输出

强、弱扩展统一关闭湍流模型和壁面函数。使用求解器默认的 `turbulence.model = laminar` 与 `wall.model = resolved`，保留 x/z 静止无滑移壁面反弹和 y 周期条件。直接使用 `run.benchmark = t16` 时输入解析也执行这一限制。脚本逐次核对求解器输出的实际配置，缺少记录或模式不符即拒绝计时。

每个 rank 在初始化时按去重后的反射边界计划输出格点数和计算组数。脚本根据案例包中每块的 x/z 截面减去其内区面积，再乘以块的 y 长度，按求解器实际块归属独立核对。每种模式的 `reflecting_work` 记录逐 rank 结果和格点数、组数各自的最大值／均值。每组最多处理 `group_size` 个格点，`active_fraction` 为格点数除以总槽位数，无任务时为 `null`。它反映尾组填充情况，不能用于推算 GPU 实际占用率或耗时。统计不参与分区决策。[四卡不均匀分区检查](../../Tests/Reviews/t16_portability_20261214.md)给出非连续分区的独立复核方法。

每个 T16 样本的 `rank0_halo_values` 记录 rank 0 的本地拷贝、发送和接收分布值数量。脚本先检查各 rank 的连续 y 向分区，再核对两个端面的紧凑通信量。截面边长为 N 时，每端有 N² 个轴向值和 4N(N−1) 个斜向值。碰到 x/z 壁面的斜向链接在本地反弹。单卡远端计数为零，多卡每步发送和接收各 2[N² + 4N(N−1)] 个值。双卡时两端邻居相同，仍须传输两个端面。此检查仅适用于上述周期方管，不增加求解器归约。逐 rank 数据另用 T74 核对。

新基线采用 10+20，历史 10+50 记录仅供追溯，不能混入新窗口比较。强弱扩展只使用第 11～30 步的纯推进计时。案例包生成、初态读取和 10 步预热在计时前完成。计时边界同步 GPU，按最慢 rank 的 20 步耗时除以 20，保留 Halo 通信与必要等待。终态检查和日志汇总在计时后完成。求解期间关闭断点、科学场、探针和 FIFO 全场输出。每轮目录仅允许 `run.log`，计时窗口内出现其他日志或每步时间与总耗时不符时拒绝该轮结果。I/O 吞吐另测，不参与扩展效率计算。

## 测试方法与结果

`T16` 使用 CPU 前处理和启用 `-DLBM_ENABLE_TEST_HOOKS=ON` 的 CUDA 求解器，分别以目标 1／2／4 rank 生成案例包，再从求解器实际采用的块映射检查每个 rank 恰好拥有连续的 y 向 slab。强扩展通常固定 `N × 4N × N` 全域；弱扩展每卡固定 `N × N × N`，只沿 y 增加全域长度。`--strong-y-factor` 可设置强扩展总域的 y 长度倍数。两种模式在各自的 1／2／4 卡对照内保持方管截面、格距、黏度和体积力不变。脚本只计入 10 步预热后的 20 步完整推进，每种卡数交错重复三次。

```sh
python3 Benchmarks/SquareDuctScaling/T16_square_duct_scaling.py \
  build/lbm3d/exaflow /path/to/new-duct-scaling \
  --preprocess build-preprocess-cpu/exaflow_preprocess --grid 128
```

### 网格规模与容量

[grids.json](grids.json) 记录基准网格。先读 `defaults`，再应用 `grids` 下对应截面边长的覆盖项。`max_grid_size` 为通用分块上限，`strong_max_grid_size_xz` 或 `weak_max_grid_size_xz` 可单独指定横截面分块上限。可用 `--grid-config FILE` 选择另一份网格配置。命令行 `--strong-y-factor`、`--max-grid-size` 和 `--max-grid-size-xz` 优先。

512 档强、弱扩展可一起运行。

```sh
python3 Benchmarks/SquareDuctScaling/T16_square_duct_scaling.py \
  build/lbm3d/exaflow /path/to/new-duct-scaling-512 \
  --preprocess build-preprocess-cpu/exaflow_preprocess --mode both --grid 512 \
  --launch-config Benchmarks/SquareDuctScaling/workstation.json
```

并行效率检验覆盖 `N=128`、`N=256`、`N=512` 三档，每档均可运行 `--mode both --grid N`。32 GB 卡上的 `N=512`、`N × 4N × N` 强扩展单卡基线仅有效区分布函数就约需 40.8 GB；仓库基准配置在 512 档强扩展时采用总域 `512 × 1024 × 512`（`--strong-y-factor 2 --max-grid-size-xz 512`），弱扩展仍采用每卡 `512³` 和 `max_grid_size=64`。完整截面块使 AMReX 只沿 y 分配，脚本仍核查实际映射。两档强扩展的总域轴向长度不同，效率只在同一档内用其单卡基线计算；512 强、弱扩展的块形状也不同，不能直接比较其绝对单步时间。案例包位于测试目录下的临时子目录。同一模式的三轮运行复用案例包，每种模式完成后立即清理，再启动下一种模式。输入、日志与 `result.json` 保留。若 AMReX 映射没有形成 y 向 slab，脚本拒绝该次计时结果，不改变求解器的分区策略。[N=32 功能检查](../../Tests/preprocess_cpu_mapping_20261206.json)覆盖 CPU 包写入和 1／2／4 卡实际映射，不能代替正式扩展效率测试。

### 历史记录

2026-12-06 在四张 V100 32 GB 卡上，使用当前重映射检查和三次交错重复得到以下中位结果。时间单位为毫秒／步；强扩展效率为 `t1/(P·tP)`，弱扩展效率为 `t1/tP`。原始单次计时、二进制与输入哈希、块映射和日志哈希分别见 [N=128](scaling_20261206_n128.json)、[N=256](scaling_20261206_n256.json)、[N=512 弱扩展](scaling_20261206_n512.json)和 [N=512 强扩展](scaling_20261206_n512_strong.json)。N=512 弱扩展在 MPI 返回码检查修改后重建；N=512 强扩展又在末态正性检查修改后重建。各档构建哈希不同，计算内核和计时设置未变。

| N | 模式 | 1 卡 | 2 卡 | 4 卡 | 2 卡效率 | 4 卡效率 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 128 | 强扩展 | 3.9841 | 2.4024 | 1.4614 | 82.92% | 68.15% |
| 128 | 弱扩展 | 1.0384 | 1.1796 | 1.2894 | 88.03% | 80.54% |
| 256 | 强扩展 | 30.8477 | 16.8562 | 8.8055 | 91.50% | 87.58% |
| 256 | 弱扩展 | 7.7009 | 8.4709 | 8.6782 | 90.91% | 88.74% |
| 512 | 强扩展，`512×1024×512` | 110.0781 | 61.4406 | 31.5992 | 89.58% | 87.09% |
| 512 | 弱扩展 | 61.1933 | 66.4935 | 67.3498 | 92.03% | 90.86% |

N=512 的原定 `512 × 2048 × 512` 强扩展单卡基线仅有效区分布函数就需约 40.8 GB，超过 32 GB 显存，因而采用表中较短的总域。N=128、256 的部分 4 卡效率低于 90%；N=512 强扩展的 2／4 卡效率为 89.58%／87.09%，弱扩展的 2／4 卡效率均超过 90%。2026-12-02 的旧构建结果保留在 [历史扩展记录](scaling_20261202.json)，不同构建间的差异不能直接归因于某个优化。

2026-12-07 在当时的混合精度构建上重跑 512 档，三次交错重复的中位值如下。脚本允许 MPI 将某个 rank 的 `CASE_MAPPING` 标记接在另一条日志行中，但仍检查每个块的唯一所有者和完整 y 向 slab。原始计时、映射及二进制／日志哈希见 [弱扩展记录](scaling_20261207_n512_weak.json)和[强扩展记录](scaling_20261207_n512_strong.json)。与前一日的数值差异不能单独归因于代码变更。

| 512 档 | 1 卡毫秒／步 | 2 卡毫秒／步 | 4 卡毫秒／步 | 2 卡效率 | 4 卡效率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 强扩展，`512×1024×512` | 110.0903 | 61.3876 | 31.7113 | 89.67% | 86.79% |
| 弱扩展，每卡 `512³` | 61.2195 | 65.9065 | 67.1032 | 92.89% | 91.23% |

同日对更新后的求解器构建运行统一的 `--mode both --grid 512` 入口，使用系统 Open MPI 的 UCX PML，三次交错重复。脚本核查了 1／2／4 卡实际 y 向 slab 映射、跨 rank Halo、10＋50 步纯推进计时和正常结束；完整记录见 [512 档统一检验](scaling_20261207_n512_both.json)。该结果与上表采用不同二进制和 MPI 启动参数，不能据此判断单项代码改动的性能收益。

| 512 档 | 1 卡毫秒／步 | 2 卡毫秒／步 | 4 卡毫秒／步 | 2 卡效率 | 4 卡效率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 强扩展，`512×1024×512` | 110.0873 | 58.7360 | 29.5935 | 93.71% | 93.00% |
| 弱扩展，每卡 `512³` | 61.2064 | 64.5300 | 65.0307 | 94.85% | 94.12% |

该方管初始条件与驱动力沿 y 均匀，计时反映当前周期轴向分区、壁面处理与紧凑 Halo 的成本；不能替代含流向结构的三维流动物理验证。

2026-12-07 对 Halo 打包后的同步做了 128³ 每卡弱扩展 A/B 试验。取消同步虽然通过 T18 与 T11 的通信和整场逐位检查，但 2／4 卡中位单步从 1.092／1.252 ms 增至 1.352／1.554 ms；随后重跑原版恢复到 1.144／1.250 ms。该改动已撤回，原始重复计时和二进制哈希见 [Halo 同步对照](halo_pack_stage_ab_20261207.json)。此结果只覆盖 128 档弱扩展。

### 性能数据有效性

建包和求解均保存启动器实际返回码。在线检查和 `--verify-files` 回读要求正常结束。Open MPI 异常退出、未同步终止或 PMIx 终止等待超时会使对应证据失效，即使返回码为零。

`status` 记录执行结果，`performance_eligible` 单独记录能否进入版本性能对照。即使 `performance_eligible=true`，128 档扩展效率也仅供参考。默认 `--resource-isolation unconfirmed`。其他作业共享资源时指定 `--resource-isolation shared`。这两种情况均保留原始计时及分区检查，不能进入正式对照。

确认所有计时窗口、所有使用的节点和设备均独占时，可传入 `--resource-isolation exclusive --isolation-evidence "调度器独占分配记录或全程监测记录的位置"`。由运行者提供可追溯的依据，脚本不会根据本机型号、设备 UUID 或调度作业号自动推断独占。还须成功完成三轮重复才具备对照资格。

默认比较会拒绝缺少上述信息或不合格的报告。用 `compare_scaling.py old/result.json new/result.json --inspect-only` 复查当前格式的非独占计时数据时，所有结果行都标记为不可用于性能验收。此开关不跳过计时窗、输入、模型或映射检查。

### 新旧版本单步对照

结果同时保留前后样本范围、同一重复序号的耗时变化中位数 `paired_change_percent` 及变慢对数 `slower_pairs`。该变化量以正值表示变慢，方向与 `saved_percent` 相反。报告仅按重复序号配对，实际交错顺序与独占状态须从两端的运行记录核实。两个版本的中位数或配对变化任一显示变慢时，`recheck` 提示复测，不据此判定性能退化。复测时保持输入、设备、分区和绑核不变，反转先后顺序。若差异可重复，再另开剖析窗口查看等待和 GPU 时间线。剖析样本不计入纯步时。

对照输出的 `before_excess_ms` 和 `after_excess_ms` 为实测多卡时间减去该版本的理想单步时间。强扩展理想值取单卡时间除以卡数，弱扩展取单卡时间。差值包括分区、同步、调度和缓存等影响，可能为负，不能直接解释为 MPI 耗时。结合绝对耗时和并行效率一起判断，避免把单卡基准变慢误判为多卡提速。

两次 T16 各完成三轮后，执行 `python3 Benchmarks/SquareDuctScaling/compare_scaling.py old/result.json new/result.json`。脚本核对 10＋20 步计时窗、物理模型、预处理程序、输入哈希、分块、实际 slab 归属、启动器、MPI 选项和 GPU 映射，从原始计时重新计算中位数。正式对照要求两份报告均明确记录 `laminar`、`resolved`、启动器和 `rank_options`。每种模式下的 1／2／4 卡都要列出每个 rank 的实际主机和设备 UUID。同一组内 UUID 必须唯一，两次运行的 rank 与设备对应关系须一致。只变更公共 MPI 选项时使用 `--compare-mpi`，要求两次使用相同的求解器和前处理程序。

完整保存两次测试的输出目录后，执行 `python3 Benchmarks/SquareDuctScaling/compare_scaling.py --verify-files old/result.json new/result.json`。目录可以整体搬迁。工具会从各自的结果目录回读配置、命令记录和日志，复核输入摘要、三轮顺序、设备映射和实际步时。不能只复制 `result.json`。程序文件摘要与整段资源独占记录仍需另外核实。

所有比较均要求报告显式记录模型、启动器、各 rank 选项及实际设备。历史模型试验请用生成报告时的版本复现。编译选项和外部机器负载仍需单独核实。

每种模式和卡数都给出新旧毫秒／步，`saved_percent = 100 × (旧耗时 − 新耗时) / 旧耗时`，负数表示变慢。2／4 卡同时报告相对于各自单卡的效率。单次样本范围重叠标记只提示波动，不能替代统计显著性检验。见 [MPI 专项记录](../../Tests/Core/mpi_profile_20261212.md)。
