# LES 冻结基线维护审查

本次从 `exaflow-les-baseline-20261218`（`8b6b3e70`）建立 `codex/exaflow-les-maintenance`。安装目录的 VERSION 为 `exaflow-les-maintenance-20261218`。原标签、冻结分支、发行包、历史摘要以及曲面开发支线均保留。适用范围沿用 [W2.2 签收单](../../../Benchmarks/ChannelWMLES/w22_20261217/README.md)。本次维护没有新增物理签收。

## 审查结论

原冻结版在用户输入处拒绝开启曲面壁面函数，但仍编译了曲面采样、反馈与约束通信，读包时也接受研究用扩展块。维护版删除前处理建表、曲面壁面律绑定、入射和响应组交换、两级限幅、力偶回传、追踪窗口及无调用方的层级测试回调。对应测试、构建目标和自动选测项同步撤下。早期研究记录仅供追溯，历史命令可在原标签中查看。

- Smagorinsky 的局部闭合、滤宽、力修正、碰撞、AA 演化及平壁 Spalding 的插值、边缘交换和压力统计保持原实现。应用层从模型选择直接生成 `PhysicsParameters`，保留缺省值和显式零值的断点身份。
- 固定 STL 保留普通 EB2 多次反射、逐源正性限幅、共有槽归并、载荷、力矩和表面输出。V23 的普通路径和首次接触矩保持原布局。
- 旧 `wall.model=eb_spalding` 以及启用 `surface.eb_wall_guard`、`surface.eb_wall_sampling` 的输入会报错。普通 V23 块尾码 01 可直接读写。研究块尾码 02 和 05 在实际读块时明确拒绝。轻量预检不扫描全部块。如需普通反射，使用原 STL 和布局，在新目录移除研究选项并重新前处理。旧研究结果继续用对应的研究版本读取。
- 安装头文件移除了 `EbWallGuard.H` 和研究成员。外部代码应使用全新 SDK 目录重新编译。求解层和单层、分层驱动按现行接口传入物理参数。不要把研究参数静默替换成默认值。

## 核验结果

本地 GPU 工作站使用 CPU OpenMP 前处理、SM70 CUDA 求解、FP32 分布存储、FP64 运算，最多同时使用两张 GPU。CPU MPI 测试最多四进程。见[实测摘录](validation.txt)。

| 检查 | 结果 |
|---|---|
| 冻结依据 | A5 五个源文件摘要一致。复核 TGV 归档 45,838 个时间步、24 份谱及 W2.2 剖面和余量 |
| 安装版数值比对 | TGV 192³、256³ 各两种模型，H48、H35 正反初态共七条 4 步轨迹，加 H35 原组奇步，8 项 AA 摘要与 C 版全部相同 |
| 双向续算 | H35 冻结版单卡第 3 步 → 维护版双卡第 4 步 → 冻结版单卡第 5 步，均匹配连续推进。日志中的 C/1 对端为原冻结发行包 |
| 独立算法测试 | 14 个 Smagorinsky 样本、2490 个 Spalding 样本、AA 1000 步双缓冲对照和有力及无力两相采样通过。模型输入和 T17 状态组通过 |
| 固定 STL | T69、T70 通过。GPU 反射单卡、采集双卡、目标路由单卡及双卡通过。NonconvexSTL 两粗步、四层，在旧包两进程写单卡读和新包单进程写双卡读两种组合中，新旧程序的 AA 逐位一致，质量、力、力矩及复合指标逐行相同 |
| 研究格式拒绝 | 在临时包构造两种旧块标记并重算外层完整性记录，验证读包器在块版本检查处拒绝。未使用完整历史研究包 |
| 接口及工程检查 | 迁移的开发测试目标编译通过。安装后外部消费者 CPU 2 项、GPU 13 项，审查单元测试 152 项，风格与模块边界检查通过 |

本轮按维护范围选测。没有重新跑长期通道流、全套四卡 T71/T73、多节点或性能扩展试验。原 TGV 网格和通道流统计限制保持不变。清理不涉及滑移界面、动网格及旋转球独立研究。

## 复现与回退

在源码根目录使用[冻结版构建环境](../../../Release/LES/README.md#脱离开发目录重建)，准备独立的空路径。OLD 指向原冻结包的安装根目录。构建脚本要求 BUILD 和 NEW 使用尚不存在的绝对路径。

```sh
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1
bash Release/LES/build.sh "$BUILD" "$NEW"
(cd "$NEW" && sha256sum --quiet -c SHA256SUMS)
python3 -B "$NEW/check.py" "$NEW/bin" --cross "$OLD/bin"
python3 -B -m Tests.Reviews.les_cleanup_20261218.cross_stl "$OLD" "$NEW"
bash Release/LES/review.sh
git rev-parse HEAD:Source
```

本次核对的 Source 目录 Git 树为 `3ca45ce2052cf229338c6eff4dbf3db9b7fe460d`。构建机上核对了 219 个源码、构建及基准文件。安装校验使用新目录的 SHA256SUMS。原发行清单只匹配原标签。需要回退时停止任务，切回 OLD 下成套的前处理程序和求解器，使用匹配的案例包及完整断点。可用以下命令取回原源码，保留维护分支。

```sh
git worktree add --detach "$RESTORE" exaflow-les-baseline-20261218
```
