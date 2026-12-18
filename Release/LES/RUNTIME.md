# ExaFlow LES 基线 · 2026-12-19

发行包面向 Linux x86_64、V100（SM70）。验证环境为 glibc 2.35、Open MPI 4.1.2、CUDA 12.2 和兼容的 NVIDIA 驱动。AMReX 与 Parallel HDF5 已链接。检查本机的 MPI 与 CUDA 动态库，特别是 libcurand.so.10 和 libcusparse.so.12。复核脚本另需 Python 3.10、NumPy 1.26.4 和 h5py 3.12.1。离线依赖包提供 Linux x86_64 CPython 3.10 的这两个模块。解压后可在当前终端设置 `export PYTHONPATH=/绝对路径/exaflow-les-baseline-20261219-deps/python`，无需安装至系统。

在解压目录执行下列命令。验证脚本只在临时目录运行，最多占两张卡。两进程 CPU 写包，缺省单卡求解。传入上一版 bin 目录时另做 H35 单卡、双卡、单卡续算。约需 4 GiB 临时空间。不同硬件或工具链的逐位差异需要另行核实。

```bash
sha256sum -c --quiet SHA256SUMS
ldd bin/exaflow
ldd bin/exaflow_preprocess
CUDA_VISIBLE_DEVICES=0,1 python3 -B check.py "$PWD/bin"
```

运行 H48/L7 短例时，从解压目录开始，使用空算例目录。换成 H35/L4 时使用 h35.inputs 或 reverse.inputs 前处理，并将 h48-run.inputs 替换为 h35-run.inputs。平壁签收配置显式选择 shifted_centered，省略该键沿用 same_cell。share/exaflow 的通用示例仅供流程演示。

```bash
base=$PWD
mkdir case-h48 && cd case-h48
OMP_NUM_THREADS=1 mpirun --bind-to none -np 2 "$base/bin/exaflow_preprocess" --config "$base/inputs/h48.inputs"
cp "$base/inputs/h48-run.inputs" run.inputs
cat >>run.inputs <<'EOF'
run.max_steps = 4
log.metrics_interval_steps = 1
log.wall_interval_steps = 1
log.planar_profile_interval_steps = 1
checkpoint.prefix = state
checkpoint.hdf5_driver = mpio
EOF
CUDA_VISIBLE_DEVICES=0 "$base/bin/exaflow" --config run.inputs
```

inputs/tgv 中保留签收工况的原输入，包括全时间窗和体场输出。短验只用 check.py。该脚本从输入提取物理配置，运行 192³ 和 256³ 的 laminar、Smagorinsky 以及三条通道轨迹，按全局块序核对四步 AA 状态和 H35 第三步。签收范围和长窗复核见同版本源码的 Release/LES/README.md。

为回退保留之前的独立安装目录、输入、原始案例包和完整断点目录。停止当前作业后把启动路径切回旧目录，使用匹配的输入和断点，输出写入新目录。请勿覆盖旧安装或混装二进制。平壁反射、层号、模型、网格与精度必须匹配。禁用曲面壁面函数，禁止用曲面研究断点续算。


## 与上一版并存

当前版本为 `exaflow-les-baseline-20261219`。保留 `exaflow-les-baseline-20261218` 的独立安装和断点。双向验证使用原版单卡第 3 步、当前版双卡第 4 步、原版单卡第 5 步。先核对两份安装，再在新安装根目录执行。OLD 是上一版安装根目录的绝对路径。

```bash
(cd "$OLD" && sha256sum --quiet -c SHA256SUMS)
CUDA_VISIBLE_DEVICES=0,1 python3 -B check.py "$PWD/bin" --cross "$OLD/bin"
```

固定 STL 使用普通 V23 反射块。研究包若带曲面采样或保护表，需要另建目录，用原 STL 和布局重新前处理。旧版单块读取接口的迁移办法见源码的 Release/LES/README.md。随包许可文件位于 notices。
