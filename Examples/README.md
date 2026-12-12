# LBM3D 用户使用手册

已安装 `lbm3d_preprocess` 和 `lbm3d` 后，复制模板、编辑文本、提交作业即可。以下示例使用 CPU 前处理和 CUDA 求解，运行机器需要相应的 MPI、OpenMP 和 GPU 运行环境。

## 第一次运行

将 [UniformFlow](UniformFlow/) 整个目录复制到可写的共享工作区，从副本中启动两个程序。以下命令假定两个程序已加入 PATH，安装目录为 `/opt/lbm3d`。使用作业系统时按站点要求申请资源并替换启动命令。

```sh
cp -R /opt/lbm3d/share/lbm3d/UniformFlow my-flow
cd my-flow

# CPU 作业，先预检，再写入案例包
mpiexec -n 2 lbm3d_preprocess --check-config preprocess.inputs
mpiexec -n 2 lbm3d_preprocess --config preprocess.inputs

# GPU 作业，前处理成功后执行
mpiexec -n 1 lbm3d --check-config run.inputs
mpiexec -n 1 lbm3d --config run.inputs
```

两次检查都应看到 `CONFIG_OK` 和零退出码。前处理检查会构造网格，不写案例包。求解检查需要可用的 GPU 和已完成的案例包，会读取包头、检查探针点表和输出路径，不加载整场初态、不推进、不写探针。预检不能保证显存足够或数值稳定。

| 文件 | 何时编辑 | 修改后执行 |
| --- | --- | --- |
| [preprocess.inputs](UniformFlow/preprocess.inputs) | 改域尺寸、格数、分块、初态或边界 | 换新包目录，重新前处理和求解 |
| [run.inputs](UniformFlow/run.inputs) | 改黏度、停止条件、日志或采样频率 | 复用案例包，重新求解 |
| [points.csv](UniformFlow/points.csv) | 移动、增加或删除探针 | 复用案例包，重新求解 |

## 核对结果

1. 前处理成功后，`package-v1/` 中有 `Header` 和 `Complete`。两阶段的 `package.directory` 必须指向同一目录。
2. 求解启动时核对网格 `128 × 64 × 64`、格宽 1、x 方向入口和出口、y/z 周期边界以及运动黏度 0.06。
3. 完成 100 步后，`centerline.csv` 包含 1 行表头和 30 行数据。3 个探针在第 10、20、…、100 步各采样一次。均匀流的密度应接近 1，x 速度接近 0.02，y、z 速度接近 0。
4. 每次正式运行在启动目录生成 `lbm3d-preprocess-*.inputs` 或 `lbm3d-solve-*.inputs`。其中记录程序版本、MPI 进程数、工作目录和生效参数。成功时末尾有 `# completed`，求解记录还包含完成步数、模拟时间和停止原因。保留这些文件、点表、案例包和作业日志以便复现。

## 再算一组黏度

把 `run.inputs` 另存为 `run-nu003.inputs`，只改下列两行。其余设置不变。

```ini
fluid.kinematic_viscosity = 0.03
probe.centerline.output_file = centerline-nu003.csv
```

在原工作目录运行 `mpiexec -n 1 lbm3d --config run-nu003.inputs`。每次求解都从案例包的第 0 步开始。若改入口速度，请同时更换两份配置中的包目录，重新前处理。

## 常见问题

| 现象 | 处理方法 |
| --- | --- |
| 提示缺少键、未知键或重复键 | 按报错文件和行号检查拼写。每个键仅写一次，前处理和求解文件分开使用 |
| 提示案例包目录已存在 | 已有包可直接用于求解。新工况使用新目录，不要提前创建包目录 |
| 提示输出路径冲突 | 换新文件名或新工作目录。确认目录支持硬链接。检查同名的 `.partial` 是否由未结束的作业占用，或由中断、发布失败的作业留下 |
| 结果只有表头 | 确认推进步数至少达到一次采样间隔 |
| 多卡启动失败 | 每个求解进程绑定一块 GPU，所有进程须访问同一案例包。前处理与求解可使用不同进程数 |

详见[参数说明](InputNames.md)。`--config` 支持均匀流前处理以及已有案例包的通用运行控制和分组探针。TGV、方管、STL、局部加密、海绵层及载荷等专用设置仍由对应的 AMReX 案例输入提供。两种输入方式分开使用。

## 从旧版单组探针迁移

旧版 `lbm3d.probe_series_*` 参数已停用。使用配置文件时，按 [run.inputs](UniformFlow/run.inputs) 设置 `probe.groups = centerline`，将原输入点表、输出路径和采样间隔分别填入该组的 `points_file`、`output_file`、`interval_steps`。保留模板中的四个字段即可输出密度和三个速度分量。沿用 AMReX 原生输入的脚本请改用 `lbm3d.probe_groups` 和 `lbm3d.probe.<组名>.{input,output,interval_steps,fields}`。

读取新 CSV 时，将时间步列名从 `reference_step` 改为 `coarse_step`。采样间隔以基础网格的完整步数为单位，即使全部探针都在细网格上也一样。对照历史数据时请按 `time` 对齐。
