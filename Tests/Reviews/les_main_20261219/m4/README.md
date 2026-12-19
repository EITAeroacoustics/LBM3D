# M4 性能与发布复核

2026-12-19。本机单、双卡短程复核和两条回退路径通过。可以提交集成审查。没有发现能在较长窗口重复的约 4% 变慢，也没有依据宣称提速。固定 STL 小算例双卡仍慢于单卡。未合并 main、推送或修改两个冻结版本。M4 仅增加测试、清单映射和记录。

## 同工况单步对照

原 main 为 80a1fa04，冻结 LES 为 844bb093（20261219），集成版为 0dc0e51a 的生产源码。使用冻结版已签收的 H35/L4 正号配置。默认路径与原 main 比，Smagorinsky 和平壁与对应冻结实现比。每行使用同一前处理包、分块、步数及输出设置。正差表示集成版用时较长。单位为 ms/粗步。

| 工况 | 对照 | 单卡对照 → 集成 | 变化 | 双卡对照 → 集成 | 变化 |
|---|---|---:|---:|---:|---:|
| TGV 192³ 默认层流 | main | 2.0271 → 2.0256 | −0.08% | 1.4370 → 1.4119 | −1.74% |
| 固定 STL 四层 | main | 2.7365 → 2.7125 | −0.88% | 4.5786 → 4.6031 | +0.53% |
| TGV 192³ Smagorinsky | LES | 2.0644 → 2.0648 | +0.02% | 1.4001 → 1.3923 | −0.56% |
| H35/L4 平壁 WMLES | LES | 1.0765 → 1.0823 | +0.53% | 0.8405 → 0.8430 | +0.30% |

[三轮明细与资源记录](results.txt)中 base 为原 main，les 为冻结版，clean 为集成版。表中优先列出较长复测。固定 STL 双卡首轮 4.6232 → 4.8019（+3.87%），无壁 LES 双卡首轮 1.3831 → 1.4384（+4.00%）。仅这两项按相反起始次序再做三轮，窗口均扩至原先 4 倍，两组复测各轮差值均出现正负变化。原始记录全部保留，未剔除慢样本。单卡与双卡固定 STL 的窗口长度不同，首轮同窗也可看到双卡更慢。对这种 32³ 底网格、每粗步 8 个最细步的小算例，优先用单卡。

## GPU 与通信

下表各项实测均与相应对照相同。寄存器列为窗口中实际启动内核的最大每线程寄存器数，按单卡 / 双卡列出。显存为较忙卡的设备已用量采样最大值（MiB，含运行上下文）。最后两列为每粗步两进程发送给对端的字节总和。

| 工况 | 寄存器 | 显存 | 点对点 | Alltoall / v | 合计 B/步 |
|---|---:|---:|---:|---:|---:|
| 默认层流 | 122 / 122 | 993.5 / 707.5 | 4,249,600 | 0 | 4,249,600 |
| 固定 STL | 122 / 93 | 429.5 / 405.5 | 1,283,504 | 250,624 | 1,534,128 |
| 无壁 LES | 126 / 126 | 993.5 / 707.5 | 4,249,600 | 0 | 4,249,600 |
| 平壁 WMLES | 136 / 136 | 659.5 / 555.5 | 594,720 | 0 | 594,720 |

- 固定 STL 双卡的活跃内核集合发生变化，93 不能解读为改进了 122 寄存器的整块推进内核。平壁的 136 来自整块推进，ChannelWall 三个内核为 76、40、40。其最大线程局部存储 352 B 与冻结版一致，不能由此推断编译器溢出字节数。
- 独立追踪第 11～14 步，覆盖两次 AA 奇偶周期。用 cudaFuncGetAttributes 读资源，第 10～14 步结束时采样 cudaMemGetInfo。同时复查生产资源日志中的 Arena 保留量及峰值 Fab，两版匹配。采样不能排除步内瞬时显存峰值。
- 按 MPI 数据类型大小计数，剔除自身，收发对账后仅算发送。双卡四组分别为 2、114、2、4 次点对点发送，固定 STL 每进程另有 16 次全交换。窗口未见归约或广播。不含初始化、文件写入、协议开销或设备内部搬运，不能当作链路硬件流量。

## 计时与适用范围

本机两张 V100-SXM2-32GB（0、2），单卡用 0。Open MPI 4.1.2、UCX 1.12.1，每 NUMA 节点一进程，按本地 rank 选卡。Release、CUDA 12.2、SM70、GCC 11.4、AMReX 26.11、Parallel HDF5，AA 分布 FP32，Real FP64，关闭测试钩子，AMREX_THE_ARENA_INIT_SIZE=0。TGV 的 ν 为 0.000025，固定 STL 为 0.02。H35 为 420×70×105、10 块，Spalding、shifted_centered、层号 4。LES 的 Cs=0.10，Δ/h=1。未修改模型、阈值或限幅。

使用同一 Ninja 生产目标文件分别重链接计时器和追踪器，安装包不含探针。预热一个窗口，再取五个不重叠窗口，另留两步避开末步输出。每个窗口开始前同步设备与进程，结束同步设备后读时钟，按较慢进程计时。每轮取五窗中位数，表中取三轮交错对照的中位数。预热和窗口宽度分别使用 TGV 40、STL 10、平壁 60 步，双卡复测 STL 40、无壁 LES 160。排除读包、启动、常规指标和科学输出，保留正常步控制开销。

约 200 ms 采样设备与进程，三批共识别 24、72、24 个进程实例，采样未见外部计算进程。短程结果仅用于集成成本判断，未做连续排他验证、正式方管强弱扩展、四卡、多节点、带输出吞吐或新物理签收。

## 独立安装与回退

从 M3 恢复包干净检出集成版及原 main，分别从零构建 CUDA 求解器和 CPU 前处理器，安装 Runtime 至独立空前缀。冻结对照从 844bb093 导出并同条件重建 CUDA 求解器。演练用原封不动的冻结发行程序。两个冻结标签的提交和两版现有发行清单校验均通过。

集成和原 main 的 Runtime 经压缩、异地解压、逐文件校验，三个程序的动态库均能解析，无工作区路径依赖。演练清空 LD_LIBRARY_PATH，PATH 仅保留系统目录，临时链接切换整个安装前缀。工作站须提供兼容的 NVIDIA 驱动、CUDA 12 数学库及系统 MPI 环境。运行包仅对应本机 Linux x86_64 / SM70，跨机部署未测。

1. 原 main 前处理并写第 3 步断点，集成版续算至第 4 步，切回原 main 至第 6 步。与原 main 连续运行相比，6 帧 FW-H 的几何、密度、速度和压力脉动逐值一致（312 行 × 15 列），末步 AA 摘要一致。
2. 集成版从安装目录的 H35 输入重新前处理。冻结版第 3 步与集成版续算第 4 步分别命中冻结 odd 和 spalding 摘要，回到冻结版第 5 步与其连续计算完全一致。平壁实际剪切和剖面输出存在，沿用冻结脚本的正性、有限值及 Ma 检查。
3. 只在相容配置间切换。保留各自输入与最后有效断点，含 FW-H 历史的主线断点不可交给独立 LES。20261218 版仅做只读完整性核验。

工作站交付目录为 `/home/hanbo/workspace/LBM/runs/les-main-80a1fa04/m4-delivery`。先在该目录执行 `sha256sum -c SHA256SUMS`。将 clean-runtime.tar.gz、base-runtime.tar.gz 分别解至空目录，进入 clean-out 或 base-out，执行 `sha256sum -c SHA256SUMS`，从 bin 运行。恢复分支使用 `git clone -b codex/les-main-integration ../les-main-m4.bundle clean`。m4-evidence.tar.gz 含原始窗口、追踪、设备记录、输入、构建脚本、配置和回退摘要。复算无需 GPU。

```bash
tar -xzf m4-evidence.tar.gz
cd evidence
sha256sum --quiet -c SHA256SUMS
python3 -B summarize.py data | cmp - results.txt
```

### 本机重测

在已加载冻结依赖的独立空工作目录中解出 evidence。将集成源码、原 main 和冻结源码分别置于 clean、base、les。将 evidence 下 build.sh、les-build.sh 复制到工作目录根部。GPU_AMREX、CPU_AMREX、HDF5_DIR、AMREX_EB2_INCLUDE_DIR 和 LES_RUNTIME 使用工作站冻结环境。取 M4 分支中的测试脚本，编译选项见证据包。以下命令仅面向本机独占 0、2 两卡的条件。

```bash
set -euo pipefail
audit="$PWD/clean/Tests/Reviews/les_main_20261219/m4"
bash build.sh clean 10
bash build.sh base 10
bash les-build.sh les 10
python3 -B "$audit/relink.py" base-gpu clean-gpu les-gpu
export CUDA_VISIBLE_DEVICES=0,2 LBM_GPU_MAP=0,2 OPENBLAS_NUM_THREADS=1
export LBM3D_LAYOUT="$PWD/clean-out/bin/lbm3d_layout"
pre="$PWD/clean-out/bin/exaflow_preprocess"
mkdir cases
for c in tgv stl wall; do
  cp -r "evidence/$c" cases/
  (cd "cases/$c" && OMP_NUM_THREADS=2 "$pre" --config pre.inputs)
done
for mode in trace timer confirm; do
  python3 -B "$audit/measure.py" "$PWD" "$mode"
done
python3 -B "$audit/summarize.py" data
mkdir deploy
for k in base clean; do
  tar cf - "$k-out" | tar xf - -C deploy
done
python3 -B "$audit/rollback.py" check deploy/base-out deploy/clean-out "$LES_RUNTIME"
```

工具风格、模块边界、169 项 Reviews 测试及证据解包复算均通过。清理仅覆盖本轮 m4 临时目录内的重复构建、解压副本、计时输出、全场包及短程断点，释放 5.34 GiB，余约 841 GiB。保留既有可复用构建、发行包、依赖、安装归档和复核证据。
