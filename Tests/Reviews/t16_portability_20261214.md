# T16 启动、模型与反射边界负载核验

2026-12-14，单节点 4 张 V100 32 GB，系统 Open MPI 4.1.2，CUDA 12.2，AMReX 26.11。工作区基于 `b89c993`，包括构建前已有的未提交改动。CPU 前处理、开启测试钩子的 CUDA 求解器和关闭测试钩子的生产程序分别干净构建。默认 FP64 运算、FP32 偏差存储。测试期间另有 IBM 开发，以下结论限于构建时按 SHA-256 冻结的源码和已复核的脚本。

## 启动与模型

- [T16](../../Benchmarks/SquareDuctScaling/README.md) 默认启动不设置卡号和 NUMA 绑定。32 档、16³ 分块的 1／2／4 卡功能检查通过。双卡默认观察到设备 0、1，显式使用 [workstation.json](../../Benchmarks/SquareDuctScaling/workstation.json) 后观察到 0、2。两种情况均按实际设备 UUID 核对。
- 进程共享单张可见卡时，脚本拒绝把双进程结果计作双卡。使用自定义可见顺序 `2,0,3,1` 时，四张卡的实际 UUID 顺序与工作站设备清单相符。
- T16 输入单独启用 Smagorinsky，以及同时启用 Smagorinsky 和 Spalding 的两个负例均在输入阶段拒绝。两者均未执行推进。离线比较器拒绝改动 `wall_model` 或 `turbulence_model` 的报告。旧版四组对照可离线复查。
- 生产版本四卡完成 60 步，没有打印设备与反射计划，同时按预期拒绝计时请求。T08、T10、T13、T21 通过。T74 单节点四卡显式绑定检查通过。未做跨节点验收。

## 构建和验证范围

- CUDA 构建使用 `LBM_DISTRIBUTION_FP32=ON`，验证和生产构建分别开启、关闭 `LBM_ENABLE_TEST_HOOKS`。独立的 `LBM_PREPROCESS_ONLY=ON` 构建使用 CPU AMReX。三者均检测到 Parallel HDF5。沿用已安装 AMReX 导出的编译参数。
- Python 3.10 运行项目四组检查，170 项通过，2 项缺少外部 L5 基准按既有条件跳过。T16 相关 17 项同时在本地 Python 3.9 通过。模块依赖和改动行风格检查通过。
- 本次聚焦部署、输入与统计的一致性。未调整 AA、Halo、壁面反弹、分区代价或计算调度，也未开展新的物理验收。

## 三档扩展配置

采用默认启动器和仓库的 [grids.json](../../Benchmarks/SquareDuctScaling/grids.json)，未传工作站预设。每档运行强、弱扩展各 1／2／4 卡，三次交错重复，10 步预热并计量后续 50 步。逐条核对 54 个窗口的模型、设备、日志哈希、计时、rank 0 收发量和逐 rank 边界任务，均通过。以下为四卡时每个 rank 的边界计划。

| 档位与模式 | 全域格点 | 单个 rank 的反射格点 | 计算组 | 有效槽位比例 |
| --- | --- | ---: | ---: | ---: |
| 128 强、弱 | 128×512×128 | 65,024 | 512 | 99.22% |
| 256 强、弱 | 256×1024×256 | 261,120 | 2,048 | 99.61% |
| 512 强 | 512×1024×512 | 523,264 | 4,088 | 100.00% |
| 512 弱 | 512×2048×512 | 1,046,528 | 8,192 | 99.80% |

128 和 256 档的进程采样中出现其他 GPU 作业。512 档也有采样未识别出进程名。扩展矩阵用于核验配置和计数，不将耗时用作版本性能对照。测试只覆盖单节点和一种 GPU 架构。

## 临时存储

三档矩阵完成后，仅调整 T16 临时案例包的清理时机，生产 I/O 保持原样。512 档运行时测得强扩展的三个包约 24 GiB，弱扩展的三个包约 28 GiB。之前同时保留约 52 GiB。按两组数据量估算，分模式释放后同时保留的案例包约为 28 GiB，不含其他文件和运行内存。未重新实测 512 档存储峰值。

最终脚本在 32 档重跑 1／2／4 卡强弱扩展各一次。每 50 ms 观察临时目录，顺序为空、仅强扩展、仅弱扩展、空。核对清理前后的输入哈希、设备、实际分区和边界统计，结果一致。原始输入、日志和汇总报告均保留。

## 不均匀分区

采用 80×48×80 方管、16³ 块、沿 y 周期，x/z 静止无滑移壁面。四个 rank 均采用 AMReX 实际分配。这个诊断不要求连续 y 分区，独立于正式强弱扩展。

| rank | 块数 | 有效格点 | 去重反射格点 | 计算组 | 有效槽位比例 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 19 | 77,824 | 1,792 | 14 | 100.00% |
| 1 | 19 | 77,824 | 3,280 | 26 | 98.56% |
| 2 | 19 | 77,824 | 6,304 | 50 | 98.50% |
| 3 | 18 | 73,728 | 3,792 | 30 | 98.75% |

从包内每个块的坐标和 `CASE_MAPPING` 逐格枚举 x/z 外边界，四个 rank 均与初始化计划吻合。并集共 15,168 格，等于 48 × (80² − 78²)。有效格点数的最大值／均值是 1.013，按边界格点和计算组统计则分别为 1.662 和 1.667。有效槽位比例按每组 128 个位置计算。上述计数仅反映任务分布，不能直接用作耗时权重。本次保留原分区策略。

以下命令可在仓库根目录单独复查。设置 CPU 前处理程序和 CUDA 验证程序的绝对路径，保持 `PYTHONPATH` 可导入仓库下的脚本。

```sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
work=$(mktemp -d) || exit 1
python3 -B - "$work" <<'PY'
import sys
from pathlib import Path
from Benchmarks.SquareDuctScaling.T16_square_duct_scaling import make_inputs
make_inputs(Path(sys.argv[1]) / "case", 80, 48, 16, 16)
PY
(
  cd "$work/case" || exit 1
  trap 'rm -rf "$work/case/package"' EXIT
  mpirun -n 4 "$preprocess" --config preprocess.inputs || exit 1
  mpirun -n 4 "$solver_hooks" --config run.inputs > run.log 2>&1 || exit 1
  python3 -B - <<'PY'
from pathlib import Path
from Benchmarks.SquareDuctScaling.T16_square_duct_scaling import (
    check_duct_work, device_placement, grid_boxes, reflecting_work, solver_mapping,
)
log = Path("run.log").read_text()
boxes = grid_boxes(Path("package/Header"))
owners = solver_mapping(log, 4, len(boxes))
device_placement(log, 4)
plan = reflecting_work(log, 4)
check_duct_work(plan, boxes, owners, 80)
print(plan)
PY
)
```

其他机器或 AMReX 版本可分配不同的块。复查时使用本次映射独立算出的边界格点数，避免硬编码上表的 rank 顺序与工作量。
