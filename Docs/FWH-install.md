# ExaFlow FW-H 独立声学工具 1.0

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

## 仅恢复已获授权的归档

`--with-repair` 安装 Python 修复入口。封装程序 `exaflow_fwh_pack` 由同版 ExaFlow 的 CPU 前处理安装提供，运行时需要 MPI 和启用 Subfiling 的并行 HDF5。请将该安装的 `bin` 目录放到 PATH 首位，并用 `command -v exaflow_fwh_pack` 核对来源。

停止写入并保留断点目录、原始父档和原绝对路径。不要直接编辑或覆盖原件。选择一个不存在的新前缀，预留足够容纳恢复副本的空间。

```sh
fwh-repair /path/to/state_10 --output /work/recovered
fwh-replay /work/recovered.xdmf
```

仅复制断点授权的完整前缀，先写数据再发布入口。断点标记不完整、父档身份或校验不符、目标已存在均须停止。回到最近一个可验证断点及其匹配父档重试。回放核对帧数和校验等级，再将作业里的 input.file 指向新入口并做配置预检。该过程不推进求解器，也不能补造丢失帧。结果 CSV 失败与源归档损坏应分别处理，前者按手册换新目标重算。

## 卸载

回到原安装介质目录，执行 `"$PY" -IB install.py "$P" --uninstall`。卸载前核对安装清单，只移除属于本次安装的文件。用户另存的结果和虚拟环境保留。已修改的安装文件会阻止卸载，请先备份并从同一介质恢复。

作业内 input.file 与 observer.file 相对于 job.inputs 所在目录。命令行输出相对于启动目录。搬迁后先用 --check-config 核对实际路径、测点首帧距离、有效接收窗与频率映射。
