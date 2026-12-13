# LBM3D 用户使用手册

已安装 `lbm3d_preprocess` 和 `lbm3d` 后，复制模板、编辑文本、提交作业即可。以下示例使用 CPU 前处理和 CUDA 求解，运行机器需要相应的 MPI、OpenMP 和 GPU 运行环境。

## 选择模板

| 目录 | 计算 | 终态检查 |
| --- | --- | --- |
| UniformFlow | 均匀来流，100 步 | `centerline.csv` 的三点时间序列 |
| TGV3D | 64³ 全周期 Taylor–Green 涡，11 步 | 第 10、11 步 `LBM_METRICS` |
| SquareDuct | 32×8×32 方管，沿 y 方向施加均匀力，400 步 | `sample_plane.xdmf` 的 1,024 个格心 |
| FixedSTL | 固定二进制球体 STL，四层显式布局 | 载荷、中心截面和表面密度 |
| NonconvexSTL | L 形非凸体，与 FixedSTL 共用 EB2 | 同上 |
| RefinedTGV | 全周期两层嵌套 | 中心截面 |
| RefinedSphere3D | 四层球体，x 入口出口，y 自由滑移和对称，z 远场，六面缓冲 | 载荷、中心截面和表面密度 |
| SquareDuctScaling | 验证版 T16，128³ 单卡示例 | 仅日志中的 50 步计时 |

UniformFlow 随基础组件安装。其余生产模板随包含基准案例的 CPU 运行组件安装。生产模板使用相同命令，分别复制到独立目录。重新计算时更换探针或截面输出名。模板用于短程检查，方管 400 步的结果不代表已到稳态。

局部加密可从 [RefinedTGV](RefinedTGV/preprocess.inputs) 的单区域或 [RefinedSphere3D](RefinedSphere3D/preprocess.inputs) 的多区域模板开始。在前处理配置中指定物理角点和层号。固定 STL 区域模式默认自动粗化固体内部，精确布局模式保留指定的块。详见[区域输入、粗化开关和布局复用](InputNames.md#用物理坐标指定加密区域)。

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
4. 每次生产运行在启动目录生成 `lbm3d-preprocess-*.inputs` 或 `lbm3d-solve-*.inputs`。其中记录程序版本、MPI 进程数、工作目录和生效参数。成功时末尾有 `# completed`，求解记录还包含完成步数、模拟时间和停止原因。保留这些文件、点表、案例包和作业日志以便复现。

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

详见[参数说明](InputNames.md)。分层截面填写物理位置，表面密度只用于分层 EB2 包。可直接在 ParaView 打开 center.xdmf 或 surface.xdmf，保持配套 HDF5 文件与之同目录。

T16 复制安装根目录下的 verification/share/lbm3d/SquareDuctScaling，前处理仍用 bin/lbm3d_preprocess，求解改用 verification/bin/lbm3d。生产版拒绝计时请求。
