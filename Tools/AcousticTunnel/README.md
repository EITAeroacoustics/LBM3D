# 静止外形声学风洞试验包

这是开放边界、四层固定网格、单个非凸物体的 P0 流程演练。适用范围见[试验协议](../../Docs/P0-static-acoustic-tunnel.md)。程序使用已安装的流场命令和独立 FW-H 包，不需重新编译求解器。默认配置只记录启动段。不要用此报告比较物理声级或作设计排序。

## 独立复跑

P0.7 已完成[自动复跑](../../Docs/P0.7-independent-replay.md)，详见[验收报告](../../Docs/P0.7-signoff.md)。下文按单个案例说明命令。独立验收只在 B 做完整恢复和改测点，D 单独重新前处理、推进和回放。

Linux Bash，Python 3.10、NumPy 1.26.4、h5py 3.12.1、Open MPI。准备 CPU 前处理器、CUDA 或 [CPU 求解器](../../Tests/Core/BackendProbe.md#mpiopenmp-求解器)和[独立声学工具](../../Docs/FWH-install.md)。本工作站可按下列步骤复跑，其他安装按实际目录设置 PATH、EXAFLOW_SRC 和 EXAFLOW_RUNTIME。使用者应先确认资源分配。工作目录需要支持硬链接。运行包与脚本目录只读，输出目录必须是新路径。

P0 工具按格子参考密度 1 换算压力。初场、密度出口和远场须与该值一致。读入二进制 STL 前先核对面片数和主机预算，文件大小检查不能代替峰值内存测量。预算核算要求四层前处理与求解预检各成功一次，AA 字节数为正。若报告拒绝续算或接收时钟，先核对归档完成标志、有效采样数、首末时刻和采样间隔，保留原始记录。

## 固定外形快速入门

从安装版本的工具目录启动。以下用已分配的 0、2 卡举例，预检与主例只用第一张，续算桥段使用两张。采样与 CPU 离线回放可拆开执行。

```bash
set -eo pipefail
source "$HOME/workspace/LBM/env.sh" current
cd "$EXAFLOW_SRC/Tools/AcousticTunnel"
export CUDA_VISIBLE_DEVICES=0,2
export PYTHONDONTWRITEBYTECODE=1
case_root=$(mktemp -d)
case_dir="$case_root/demo"
python3 plan.py trial.json "$EXAFLOW_RUNTIME/share/exaflow" "$case_dir"
python3 workflow.py flow "$case_dir"
python3 workflow.py listen "$case_dir"
python3 report.py "$case_dir"
python3 view.py "$case_dir"
echo "$case_dir/report.html"
```

- `plan.py` 只用 Python 标准库。读 `trial.json` 和安装目录中的 L 形 STL 及外流模板，生成 `plan.json`、归一化 STL、双配置、声学作业及测点表。固定原点 (16,16,16)，+x 来流，从 +z 方向俯视时 +y 在图上方。默认长度单位 1 mm，来流 11.778 m/s，声速 340 m/s，密度 1.2 kg/m³，运动黏度 1.5×10⁻⁵ m²/s。D 取横向跨度，输入参考面积为沿 x 的名义投影面积。`--stl` 只用于满足相同坐标、尺度和网格留距的二进制单体。体网格和采样点支撑仍由现有 AMReX/EB2 与原生预检生成。
- 四层 h 为 1、0.5、0.25、0.125。速度单位为声速乘 √3。若用户改动归档、声速、初始场或来流，需重新核对相似性和采样时钟。预检不允许通过直接修改生成的输入绕开试验单。前处理器与所选求解器联合预检流场和盒面支撑。阶次、网格、模型及双面定义固定。
- `steps` 是粗步数，P0 限 16～512 步且以采样步结束，`stride` 是同步间隔。`band_hz` 选取完整发射记录上的频点，`max_spacing_hz` 是允许的最大频点间隔。接收窗按实际时延另算。算表用包络半径给出保守初筛，实际窗口以 FW-H 为准。例中 18～40 kHz 为两条测试谱线的选择区间，不代表经验证的可用频带。
- `budget.json` 在求解预检后生成。磁盘估算预留四份归档（连续、桥段、恢复、独立回放）、六份 AA 及 32 MiB 杂项，以运行时数据核对。AA 仅为存储下界，CPU 按 `ram_limit_mib`、CUDA 按 `gpu_limit_mib` 检查。主例进程峰值 RSS 与离线回放预估分别核对主存预算。CUDA 另核对采样显存。预算不含安装和编译，不提供操作系统硬限额。
- `listen`、`compare` 和 `move` 在独立目录用 `fwh --numpy` 预检和积分，不占用 GPU。`pressure.csv` 是无量纲结果，`pressure_si.csv` 给出秒或 Hz 及 Pa。`loads.csv` 的力作用在物体上，力矩中心来自运行日志。`wall.csv` 取最上游一块面元。`wake.csv` 记录终态截面速度，坐标由输出网格读取。`review.json` 与 `report.html` 给出适用限制和测点时程。图中固壁与盒面按各自有效窗取值，不直接相加。

## CPU 独立复跑

在已分配四核的单节点上可用下列命令。工作站环境提供 `EXAFLOW_CPU_SOLVER`，其他安装将其设为 CPU 版 `exaflow` 的绝对路径。`flow` 与 `restart` 都要加 `--cpu`。前处理与回放各用一线程，求解每秩取 `OMP_NUM_THREADS`，未设时取 1。双秩桥段的总线程数不得超过进程允许使用的 CPU 数，实际核数和亲和性由作业环境分配。

```bash
set -eo pipefail
source "$HOME/workspace/LBM/env.sh" current
cd "$EXAFLOW_SRC/Tools/AcousticTunnel"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
case_root=$(mktemp -d)
case_dir="$case_root/cpu"
python3 plan.py trial.json "$EXAFLOW_RUNTIME/share/exaflow" "$case_dir"
python3 workflow.py flow "$case_dir" --cpu
python3 workflow.py restart "$case_dir" --cpu
for action in listen compare move; do
    python3 workflow.py "$action" "$case_dir"
done
python3 report.py "$case_dir" --full
python3 view.py "$case_dir"
```

CPU 主例和尾段各用一秩，桥段用两秩。完整报告沿用 AA、声源和声压 CSV 的一致性要求。CPU 主例报告显示峰值 RSS，`device_max_logged` 为 `null`。两种流程使用各自的新目录。该对照只验证同一后端的变秩续算。

## 跨卡续算与离线改测点

接续上面的主例。只改测点时，单独执行下方的 `move`，无需重新求解。完整对照才依次执行全部命令，每个动作只执行一次。`--full` 需要三个回放目录及恢复链齐全。

```bash
python3 workflow.py restart "$case_dir"
python3 workflow.py compare "$case_dir"
python3 workflow.py move "$case_dir"
python3 report.py "$case_dir" --full
python3 view.py "$case_dir"
```

默认 CUDA 路径的 `restart` 串行执行关闭声源采集的对照、1→2 卡桥段与 2→1 卡尾段。只允许两张不同 GPU，按 Open MPI 本地 rank 绑定。`listen` 读取上级目录中已封卷的 XDMF 和配套 HDF5。生产归档使用同步 MPIO，不读取旧分片。`compare` 通过 `../resume/fwh.xdmf` 读取恢复归档，`move` 通过 `../fwh.xdmf` 读取原档并将三个测点半径增加 10%。迁移时保留案例目录的相对结构，断点所引用的父档须保留原绝对路径。报告复核任务文件、测点和压力表摘要，兼容旧目录中的独立归档副本。`--full` 复核全部对照。原始父档及断点不可改名。若未提供额外细步验证，报告保留 `fine_coverage=false`。使用新目录重试，避免与已有输出混用。

## 改来流

另存试验单，原案例及声源保持不变。沿用快速入门的环境与 `case_root`，在工具目录生成 D 例。

```bash
python3 - "$case_root/D.json" <<'PYTHON'
import json, sys
from pathlib import Path
spec = json.loads(Path("trial.json").read_text())
spec["velocity_m_s"] = 10.0
Path(sys.argv[1]).write_text(json.dumps(spec))
PYTHON
case_dir="$case_root/D"
python3 plan.py "$case_root/D.json" "$EXAFLOW_RUNTIME/share/exaflow" "$case_dir"
```

按快速入门从 `workflow.py flow` 运行至 `view.py`。不要复用 B 的前处理包或仅修改回放背景速度。三类负例随[自动验收](../../Docs/P0.7-independent-replay.md)执行。

## 开发验证专用

仓库中可运行 `python3 test_plan.py -v`。可选的 `verify_substeps.py` 只适配受信任、与主线同源的 Ninja CUDA 构建。它在临时目录单独编译层级驱动的诊断副本，重复设备链接，不写入已有构建。调用两种细层填充完成点的只读物理分布统计，包括各细层有效格，可能包含下层覆盖区。该额外工作不得用于性能计时。使用同一包从初态推进，并和生产 AA 末态逐位对照。当前构建把设备链接对象保存在运行库薄归档内。诊断脚本读取成员表，在临时目录生成包含替换对象的普通归档，避免临时目录改变相对路径。B、D 共用一次编译的诊断程序，分别运行下面的 observed 段。封存后的[只读复核](../../Docs/P0.7-independent-replay.md)同时检查两例，D 不需要 C 对照。

```bash
python3 verify_substeps.py "$gpu_build" "$case_root/observe"
mkdir "$case_dir/observed"
(
  cd "$case_dir/observed"
  ln -s ../package package
  sed '/^surface_sampling/d;/^plane\./d;/^surface.output/d;/^checkpoint.interval/d' ../run.inputs >run.inputs
  CUDA_VISIBLE_DEVICES=0 "$case_root/observe" --config run.inputs >solve.log 2>&1
)
```

P0.7 封存后的 B、D 在此停止，按复跑说明运行只读核验。下列命令仅用于尚未封存、已完成 C 对照的独立 B 工作副本。

```bash
python3 report.py "$case_dir" --full
python3 view.py "$case_dir"
```
