# ExaFlow FW-H 独立声学工具 2.0

本套件读取 ExaFlow 0.2.0 生成的 `EXAFLOW_FWH_V2`。生产归档须带第二代同步 MPIO 标记，回放、续算与修复均拒绝旧数据。请用新案例重新采样。可选积分进程须使用 FWH2 协议，修复工具须与本套件配套。请使用新安装目录，保留旧安装与原始数据。

交付目标为 Linux x86-64、本地支持硬链接的目录、CPython 3.10 和独立虚拟环境。使用已验证组合 NumPy 1.26.4、h5py 3.12.1。声学计算和归档回放无需开发目录、求解器、GPU、MPI 或网络。可选的生产归档修复另需下文所列原生工具。包内含人工示例和离线手册，不包含解释器及第三方依赖。安装前核对交付包的 SHA-256，在存放安装包的目录执行以下步骤。保留安装介质供卸载。

```sh
tar -xzf exaflow-fwh.tar.gz
cd exaflow-fwh
python3.10 -m venv "$HOME/fwh-env"
PY="$HOME/fwh-env/bin/python"
"$PY" -m pip install --no-index --find-links /path/to/wheels numpy==1.26.4 h5py==3.12.1
P="$HOME/.local/exaflow-fwh"
mkdir -p "$HOME/.local"
"$PY" -IB install.py "$P" --with-repair
export PATH="$P/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

已有独立依赖环境可直接指定 PY。安装目录须为尚不存在的独立子目录，父目录须存在。安装时校验文件清单，命令绑定当前解释器，之后请勿移动虚拟环境。省略 `--with-repair` 仅安装声学和回放能力。手册见 `manual.html`。

```sh
mkdir -p "$HOME/fwh-work"
cp -R "$P/examples/fixed" "$P/examples/rotor" "$HOME/fwh-work/"
cd "$HOME/fwh-work/fixed"
fwh-replay fwh.xdmf
fwh --estimate job.inputs pressure.csv
fwh --check-config job.inputs pressure.csv
fwh job.inputs pressure.csv
cd ../rotor
fwh job.inputs pressure.csv
```

示例为人工信号。每个目录应出现一对新的结果文件。固定盒只含 box，双桨含 fore、aft 和 pair。固定盒同时输出时域和直接频点，双桨仅输出时域。作业必须填写 `reference.velocity`，静止介质填 `0 0 0`。配置预检检查时间轴和接收窗，正式运行才会逐帧校验并积分。重算用新目标名。人工档没有求解器的断点授权，不能用于修复。

## AMReX 积分与独立 CPU 参考

生产作业优先使用已配置的 AMReX 积分程序。安装时可用 `install.py <安装目录> --amrex "$KERNEL"` 绑定同版外部程序，记录其绝对路径和 SHA-256。该程序由使用者管理，卸载工具包时保留。如未绑定，`fwh` 自动选用与它同目录的 `exaflow_fwh_kernels`。从源码执行模块时仅检查 `acoustic.py` 所在目录。请只在可信的程序目录中安装。没有绑定或同目录程序的发行包继续使用独立 NumPy。

估算、预检和正式积分遵循相同的选择顺序。显式 `--amrex "$KERNEL"` 可指定另一个程序，`--numpy` 可明确选择独立 CPU 参考，两者互斥。绑定的程序丢失或摘要变化、原生程序不可执行、超出容量或运行失败时，默认作业报错停止。`fwh-replay` 和 `fwh-repair` 的入口不变。

构建原生程序时另取同版源码，从仓库根目录按目标硬件选择下面一组命令。需要 CMake 3.25 以上、Ninja、相应的 3D 双精度 AMReX 安装和匹配的依赖。变量 `CPU_AMREX` 和 `GPU_AMREX` 应分别指向包含 AMReXConfig.cmake 的目录。两组构建使用不同目录。

```sh
cmake -S Postprocess/FWH -B build-fwh-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DAMReX_DIR="$CPU_AMREX"
python3 -B Tools/incremental_build.py build-fwh-cpu exaflow_fwh_kernels
python3 -B Tests/FWH/check_native.py "$PWD/build-fwh-cpu/exaflow_fwh_kernels"

cmake -S Postprocess/FWH -B build-fwh-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DAMReX_DIR="$GPU_AMREX" -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"
python3 -B Tools/incremental_build.py build-fwh-cuda exaflow_fwh_kernels
python3 -B Tests/FWH/check_native.py "$PWD/build-fwh-cuda/exaflow_fwh_kernels"
```

CUDA 构建前按目标 GPU 设置 CUDA_ARCH。使用同版可执行文件的绝对路径，例如在样例目录执行下列命令。

```sh
fwh --amrex "$KERNEL" --estimate job.inputs accelerated.csv
fwh --amrex "$KERNEL" job.inputs accelerated.csv
fwh --numpy job.inputs reference.csv
```

每个独立接收窗启动一个单进程程序。原生程序可使用带 MPI 的 AMReX 构建，直接启动 fwh，避免多个进程写同一结果。按分配资源设置 OMP_NUM_THREADS 和 CUDA_VISIBLE_DEVICES。首次使用建议先对照独立计算的结果与总耗时。程序启动、进程间传输和逐测点有序累加可能抵消并行收益，尤其是小作业。

原生计算负责固定面时延、时域声压项和有序累加，以及旋转面传播和声学项。时间窗、固定面直接频谱和旋转四节点插值继续在 Python 端处理。估算与预检会核对程序路径，正式积分才启动子进程。运行记录包含程序摘要和实际后端。执行失败停止发布。估算按每个独立接收窗为运行时和传输窗口保守预留 641 MiB，另计原生数组。此项按 CUDA 主机端开销估算，CPU 实际用量通常更低，运行时和内存池预留随平台变化。估算无法保证设备可用容量。

固定面原生回放按实际估计组预检。设组内面元总数为 P，观测点数为 O，E 为帧数减去时间差分阶数的一半。须满足 `max(P,E) × O ≤ 2147483647`。缩短源帧批次不会改变这个上限。旋转窗单独检查面元数。各驻留窗口的原生数组合计纳入预算。正式运行时，同版 AMReX 程序在分配窗口数组前提供专用设备的编号和物理容量。按同一作业、同一设备累计所有同时驻留的独立窗口，重复标签和联合窗口只计一次。即使将并行工作线程数设为 1，独立窗口仍会共存。不提供设备信息的旧版程序无法进行同卡合计检查。CPU、托管内存不采用专用显存上限。容量检查不预留资源，其他作业和运行时开销仍可能导致分配失败。

固定窗的射线、时程和源项数组合计 `8 × (9PO + EO + 8P)` 字节。旋转窗的输入输出合计 `8 × 14P` 字节。两者均按 FP64 核算。估算阶段把数组的逻辑字节数计入主机预算，上述每窗余量中含 1 MiB 锁页传输缓冲。正式运行时，Python 发送载荷前复核每个数组的长度，同版原生程序用相同的长度核算并分配 AMReX 缓冲。两端预算不一致时终止作业。专用显存按工作程序报告的 AMReX 对齐粒度逐数组向上取整，再合计同卡窗口。只报告编号和物理容量的旧程序按逻辑字节数合计。锁页缓冲只计入主机预算。

## 仅恢复已获授权的归档

独立回放先按 HDF5 数据集形状估算几何、校验暂存和相邻帧所需的主机内存。修复在复制授权前缀前和最终复读时分别检查。预算考虑当前主机可用内存和可读取的 cgroup v2 限额，不含调用方额外保留的帧。

有序固壁逐面校验面积和质心，每批最多 8,192 个面元，每个面元最多 12 个顶点。计数、偏移和索引按整面核算，三角形向量、叉积和矩计算按单批暂存估计。各表面几何需要同时保留，几何校验与帧校验的暂存取较大值。作业估算同时覆盖声学计算所需的几何空间，避免重复累加互斥阶段。预算用于判断是否可以开始读取，实际进程峰值还受 NumPy 和 HDF5 内部分配影响。

目标目录需同时容纳断点授权前缀的临时镜像与新 MPIO 文件。复制前按授权帧、时间轴和几何估算两份数据，封装前按实际镜像大小再检查剩余空间。归档发布使用硬链接。首次估算不含 XML 及 HDF5 元数据，请另留余量并核对配额。

`--with-repair` 安装 Python 修复入口。封装程序 `exaflow_fwh_pack` 由同版 ExaFlow 的 CPU 前处理安装提供，运行时需要 MPI 和并行 HDF5。封装程序由 AMReX 管理运行环境，只允许单进程调用。修复输出使用同步 MPIO，可省略驱动选项或指定 `--hdf5-driver mpio`。请将该安装的 `bin` 目录放到 PATH 首位，并用 `command -v exaflow_fwh_pack` 核对来源。

停止写入并保留断点目录、原始父档和原绝对路径。修复工具要求断点头带有 `mpio storage=2`，并通过随包提供的 `mpio.py` 校验生产父档。当前工具不读取历史分片归档。不要直接编辑或覆盖原件。选择一个不存在的新前缀，预留足够容纳恢复副本的空间。

修复适用于含单条 `FWH_BOX 1` 授权的单域断点。CPU 与 CUDA 生成的分层曲壁断点均需保留完整的 `eb_wmles=v1` 模型标识，支持 Spalding 和 PGE 两种壁面律。联合多域断点不在此工具的支持范围内。

```sh
fwh-repair /path/to/state_10 --output /work/recovered
fwh-replay /work/recovered.xdmf
```

仅复制断点授权的完整前缀，先写数据再发布入口。断点标记不完整、父档身份或校验不符、目标已存在均须停止。回到最近一个可验证断点及其匹配父档重试。回放核对帧数和校验等级，再将作业里的 input.file 指向新入口并做配置预检。该过程不推进求解器，也不能补造丢失帧。结果 CSV 失败与源归档损坏应分别处理，前者按手册换新目标重算。

## 卸载

回到原安装介质目录，执行 `"$PY" -IB install.py "$P" --uninstall`。卸载前核对安装清单，只移除属于本次安装的文件。用户另存的结果和虚拟环境保留。已修改的安装文件会阻止卸载，请先备份并从同一介质恢复。

作业内 input.file 与 observer.file 相对于 job.inputs 所在目录。命令行输出相对于启动目录。搬迁后先用 --check-config 核对实际路径、测点首帧距离、有效接收窗与频率映射。
