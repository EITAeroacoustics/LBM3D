# 静止固壁采样与回放

配套目录与同版 ExaFlow 运行程序一起使用。运行前把安装目录下的 bin 加到 PATH，指定一张可用 GPU。独立回放使用 CPU、Python 3.10 以上、NumPy 和 h5py。修复还要求同版前处理安装目录中的 exaflow_fwh_pack 在 PATH 中。示例使用格子单位。

## 从混合面开始

在配套目录根部运行以下命令。保留原件，复制到新的工作目录，每次试验均使用空输出位置。

```sh
sha256sum -c SHA256SUMS
cp -R Mixed trial
cd trial
exaflow_preprocess --config preprocess.inputs
exaflow --check-config run.inputs
exaflow --config run.inputs
python3 -B ../replay.py fwh.xdmf
```

预检完成实体绑定、几何和支撑检查。正式运行推进两个粗步，得到 fwh.xdmf 与 fwh.h5。默认 MPIO 可直接在 ParaView 打开 `fwh.xdmf`。显式使用 Subfiling 时保留原路径、入口 inode、配置及全部数据分片，运行 `python3 ../subfiles.py fwh.h5 viz` 导出后打开 `viz/fwh.xdmf`。回放摘要应显示首末步 1、2。samples 是全部帧的面元记录数。检查完整性标记 P4_ROWS_2。

| 示例 | 输入几何 | 输出面 |
|---|---|---|
| Single | 匿名固定单体 | solid |
| Dual | 装配中的 lower 和 upper | lower 和 upper |
| Mixed | 同一装配及包围盒 | lower、upper 和 envelope |

另外两例将复制命令中的 Mixed 换为相应目录名，并使用新的工作目录。三个示例的 run.inputs 都是完整求解输入。

## 设置采样

- `surface_sampling.output` 必填，写文件前缀，省略扩展名。已有输出受保护。
- `interval_steps` 和 `start_step` 均在 `surface_sampling.` 下设置，默认均为 1。`end_step` 默认不限，起止均包含在内。按绝对粗步编号的整数倍采样。例如从第 3 步开始每 2 步采一次，首帧是第 4 步。
- 包络用 `shape`。固壁用 `surface_sampling.bodies` 列出实体名，匿名单体填 `solid`，每个实体最多绑定一次。面元由最细层壁面几何自动提供，使用流体侧可见格心重构。若窄缝支撑不足，请核对实体位置和局部网格后重新预处理。
- 固定可穿透面可省略 `type = permeable`。长方体设置 shape = box、lower_corner 和 upper_corner，详见 Mixed。圆柱设置 shape = cylinder、axis、center、radius 和 length。长方体六面与圆柱两端盖分别对齐到最近网格面。包络及完整插值支撑应处于同一层，避开壁面及吸收区。
- 密度和惯性系流体速度取自面元质心，压力脉动为密度减 1 后除以 3。静止壁面压力积分忽略黏性牵引。盒面和实壁用于不同积分方案，勿重复叠加。

## 恢复与迁移

仅 Mixed 生成断点。在上述 trial 中执行以下命令。保留断点记录所指的父归档及原路径，使用未占用的输出前缀。

```sh
python3 -B ../repair.py state_1 --output prefix
python3 -B ../replay.py prefix.xdmf
```

恢复只复制第 1 步授权的前缀，不推进求解器，父文件仍含两帧。继续仿真时使用原案例包和采样配置，设置 `restart.path = state_1`，另选采样及断点输出前缀。旧 P4_ROWS_1 仅供独立回放，需重建历史才能续写或修复。纯固定盒保持 P3_ROWS_1。配套目录不含旋转源和声学积分程序。
