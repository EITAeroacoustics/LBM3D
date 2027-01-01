# CPU 与 CUDA 共用计算探针

从同一份源码构建两个可选的 `lbm3d_backend_probe` 目标。CPU 端使用前处理器依赖，CUDA 端使用求解器依赖。探针固定检查 FP32 存储与 FP64 计算，没有链接求解器或更改生产执行策略。使用新的输出目录，单秩各运行一次。直接启动的探针不读取 `LBM_GPU_MAP`，运行 CUDA 探针前须将 `CUDA_VISIBLE_DEVICES` 限定为本次获分配的一张卡。

```sh
python3 -B Tools/incremental_build.py "$CPU" lbm3d_backend_probe
python3 -B Tools/incremental_build.py "$GPU" lbm3d_backend_probe
"$CPU/lbm3d_backend_probe" amrex.the_arena_init_size=0 > "$out/cpu.log"
"$GPU/lbm3d_backend_probe" amrex.the_arena_init_size=0 > "$out/gpu.log"
python3 -B Tests/Core/check_backend_probe.py "$out/cpu.log" "$out/gpu.log"
```

- 以 AMReX Box 的坐标为独立参考，检查负原点、非整组尾部及大于 32 位的 Halo 偏移。大盒只分配选中的点。
- CUDA 端在计时前调用生产路径的 `BorrowedDeviceAddress`，要求接受非空 AMReX `DeviceVector` 的首地址和第二分量地址，拒绝普通栈变量地址。CPU 端不执行该检查。
- 对无力及有力 D3Q19 碰撞各选取 17 种输入。用 Python 独立参考检查 646 个分布值和质量、动量。FP64 采用探针规定的绝对舍入界，FP32 编码须逐位一致。
- 对正常及注入两项越界值的输入，检查联合归约的异常数、首个异常位置和过滤后的最大值。该结果不适用于有序的 IBM 载荷累加。
- 在同一设备上交错执行固定 128 线程与 AMReX 默认配置，检查每个分布值、存储位及尾部哨兵。计时只包括启动及流同步，不代替整包基准。

容量与恢复测试中，T75、T77、T81、T83 使用 `--default-mapping-only` 省略分区和权重参数。仍按各自矩阵切换进程数。未指定此开关时保留历史复现行为。

## MPI/OpenMP 求解器

`LBM_CPU_SOLVER=ON` 选择开发中的 CPU 后端。默认求解器仍为 CUDA。CPU 求解和仅前处理分别构建，不能同时启用 `LBM_PREPROCESS_ONLY` 和 `LBM_CPU_SOLVER`。正式 CUDA 运行包拒绝混入 CPU 求解目标。两种求解器使用相同的模型、案例包、用户输入和断点格式。

CPU 依赖为三维 MPI/OpenMP AMReX、双精度 Real 和粒子、并行 HDF5、Open MPI 5.0.11。工作站已有的 CPU AMReX 满足要求。以下命令在源码根目录执行，使用现有依赖环境、可用的 CPU 前处理器和独立目录。安装 SDK 时给 CPU 与 CUDA 指定不同前缀。

```sh
cmake -S . -B "$cpu" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLBM_CPU_SOLVER=ON -DAMReX_DIR="$CPU_AMREX" -DHDF5_DIR="$HDF5_DIR" \
  -DMPI_C_COMPILER="$MPI_C_COMPILER" -DMPI_CXX_COMPILER="$MPI_CXX_COMPILER"
python3 -B Tools/incremental_build.py "$cpu" -j 8 exaflow lbm3d_aa_double_buffer_contract
cmake --install "$cpu" --prefix "$cpu_prefix"
OMP_NUM_THREADS=2 "$cpu/lbm3d_aa_double_buffer_contract"
OMP_NUM_THREADS=2 mpirun --map-by slot:PE=2 --bind-to core -np 2 \
  "$cpu_prefix/bin/exaflow" --config "$run_inputs"
```

每个 MPI 进程显式分配 OpenMP 线程和物理核。单进程可直接执行，先设 `OMP_NUM_THREADS=1` 建立基准。按默认分区测试不同进程和线程组合。CPU 求解无需 GPU 绑定脚本。普通求解日志含 `# solver_backend=cpu`。CPU 容量按实际主机缓冲合计，MPI 计时中的流事件用同步调用墙钟毫秒数表示。D2H/H2D 字段对应主机暂存复制。启动时间可能包含计算，避免重复累加各段时间。

**浮点要求**　在原生 x86-64 构建时探测硬件和编译器 FMA 支持。探测成功时默认 `LBM_CPU_FMA=ON`，核心及其 C++ SDK 调用方一起使用 `-mfma -ffp-contract=fast`，保持 AA 推进和 IBM 碰撞后重算的舍入策略一致。不使用 fast-math。检查构建缓存与所有运行节点，开启该选项的程序需要带 FMA 的处理器。面向不确定的目标节点时显式设 `-DLBM_CPU_FMA=OFF`，同时避免外部编译参数强制新指令集。该配置保留 CPU 内部一致性检查，跨 CUDA 的逐位一致性需另验。

**跨后端复测**　使用同版前处理器生成两份 T08 报告。CUDA 命令需分配两卡并设置现行设备掩码。CPU 进程覆盖 1、2、4 秩，分别与相同步数的单秩 CUDA 比较。保留 T08 的马赫数、23 分量位置哈希和统计量绝对差上限 `1e-9`。两端一起加 `--smagorinsky-cs 0.1` 可复测 LES，另选新的输出目录。

```sh
tgv=Benchmarks/TGV3D
python3 -B "$tgv/T08_gpu_smoke.py" "$gpu/exaflow" "$out/cuda" \
  --preprocess "$writer" --two-gpu
OMP_NUM_THREADS=2 python3 -B "$tgv/T08_gpu_smoke.py" "$cpu/exaflow" "$out/cpu" \
  --preprocess "$writer" --cpu --mpi-options='--bind-to none' \
  --cuda-reference "$out/cuda/result.json"
```

- T11 使用单独的 `LBM_CPU_SOLVER=ON`、`LBM_ENABLE_TEST_HOOKS=ON` 构建。用 `OMP_NUM_THREADS=2 python3 -B "$tgv/T11_mpi_bitwise.py" "$cpu_hooks/lbm3d_solver_contract" "$out/fifo" --cpu --preprocess "$prep/lbm3d_preprocess_contract"` 检查 1 至 4 秩的奇偶步整场字节，包含不能均分的 3 秩。
- 安装消费使用 `Tests/PackageConsumer` 和 CPU AMReX。模板检查 `Tests/Core/installed_cases.py` 加 `--cpu`，同时提供 CPU 原生参考程序。FW-H 联合面用 `Tests/FWH/p5/check_online.py --cpu --with-joint`，传入 `--owner "$cpu/fwh_joint_case" --preprocess "$writer"`。
- 涉及断点、边界和 IBM 时，分别验证 CPU 写 GPU 读、GPU 写 CPU 读。对照未中断的同一步完整分布。MPI 秩数改变可能导致 HDF5 载荷偏移不同，使用 `lbm3d_compare_state` 按各级身份和块编号比对。小球还须核对各层步数与载荷。短步软件回归不代表工程物理验收。
- 用 `python3 -B Tests/FWH/check_p3_archive.py --cpu --preprocess "$writer" --solver "$cpu/exaflow"` 检查 FW-H 采样。圆柱面的本地和跨秩插值须按相同次序和舍入方式累加。第 3 步由 2 秩转为 1 秩续算后，逐帧对照 8 步连续输出。另加 `--compare-sampling` 核对采样开关对流场和断点的影响。
- 用 `python3 -B Tests/FWH/check_p4.py --cpu --preprocess "$writer" --solver "$cpu/exaflow"` 核对单体与双体表面。原生质心密度和 FW-H 四分量中的密度须按面元逐项相等。

### 曲壁跨后端验证

常规求解和预检在日志中写一条 `# solver_backend=cpu` 或 `# solver_backend=cuda`。T16 计时模式保持原有输出。CPU 和 CUDA 主机端选择曲壁采样点时，距离平方和的舍入差可能改变等距供体的先后次序。GNU 和 Clang 对 CPU 的 `WallVelocityPlan.cpp` 关闭浮点收缩，AA 与碰撞后重算沿用原配置。

CPU 开启硬件 FMA 时，EQ3 的速度平方先计算 y 分量的平方，再依次融合 x 和 z 分量。投影二次项先舍入并复用于三次项。Smagorinsky 判别式将松弛时间的平方与应力项融合。两端均先计算单条压力再按格子方向累加，反射质量先舍入基项再融合梯度修正。这些顺序用于减少写回 FP32 时的中点分歧。更换编译器、GPU 架构或关闭 FMA 后须重新对照。

在工作站分配两张 GPU 和对应的 CPU 核后，用同一份 D12 四层球包复测两条壁面律。需要 NumPy、h5py 和启用测试钩子的构建目录中的断点比较器。使用全新输出目录。

```sh
python3 -B Tests/Core/backend_parity.py "$out/parity" \
  --preprocess "$writer" --cpu "$cpu/exaflow" --cuda "$gpu/exaflow" \
  --compare-state "$TEST/Tools/verification/lbm3d_compare_state"
```

PGE 与 Spalding 分别计算至第 3 粗步。在第 1、2 步从 CPU 单秩转 CUDA 双秩，并反向复测。逐层按盒号比对 AA，核对 4 个探针、656 个壁面采样点、载荷、10,544 个 FW-H 面元及各段授权摘要。三步快测能检查供体选择及奇偶换秩，不代表长时载荷或声学精度验收。

涉及碰撞、压力积分或壁面回写舍入时，用另一新目录追加 `--continuous`。两种壁面律各自连续推进 64 个粗步，逐帧核验壁面、载荷、探针及 FW-H，在第 31、62、64 步检查 AA 和授权。该窗口用于捕获单步舍入差传播，不能抵扣上面的双向续算检查。

压力梯度与跨后端舍入变更另做[低黏度 D48 双壁律检查](../../Benchmarks/CurvedWMLES/README.md)，给生产检查脚本同时传入 `--solver` 和 `--cpu-solver`。高壁面雷诺数下，PGE 以两个解析上界的较小者作为二分上端，仍做 52 次二分。要核对压力梯度修正实际激活后的壁面数据，保留 `1e-12` 绝对差上限。

### 固定加密的 CPU 并行复测

层间复制、入射重建和限制的每个任务独占目标槽。CPU 使用 AMReX 的 `ParallelForOMP`，各循环结束后由原调用线程执行下一阶段或 MPI 交换。CUDA 沿用原线程块宽度。限制时每个物理方向的八个子格仍按原顺序合并。

- 使用相同的 CPU AMReX、FMA 配置和默认分区，分别用单线程和多线程运行 `lbm3d_refinement_sparse_gap_contract`。用 1、2、4 秩核对半步与整步响应、跨零平移、质量漂移及 [T31](../../Benchmarks/Refinement/T31_sparse_diagonal_gap.py) 的完整分布字节。CPU 启动时直接绑定物理核，省略 GPU 包装器。
- 复用同一案例包对照改动前后的四层 D48 和五层 D96。开启 PGE 曲壁、载荷与壁面采样，按奇偶粗步分别核对各层时钟、AA 数据与边界槽、载荷及面元字段。改变进程数续算时按块号比较。
- 小块双层周期涡用独立的纯推进窗口检查线程开销。曲壁作业交错运行同一输入，分别报告端到端墙钟和每秩峰值内存。单独记录的层间计时只用于定位，不能与整作业时间累加。
