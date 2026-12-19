# LES 与主线集成 · M0～M2

后续核验见 [M3 物理与集成回归](M3.md)、[M4 性能与发布复核](m4/README.md)和 [M5 合并前审查](M5.md)。

2026-12-19。本地 GPU 工作站的独立分支 `codex/les-main-integration` 已通过本轮短程集成检查。建议进入 M3。未推送，未合入 main，未更新冻结版本，未扩大物理签收范围。

[范围及回退点](SCOPE.md) · [核验摘要与原始数值](checks.md) · [冻结版物理依据](https://github.com/EITAeroacoustics/LBM3D/blob/exaflow-les-baseline-20261219/Release/LES/README.md)

## 审查结果

1. **范围与接口**　从 `main@80a1fa04` 移植 `844bb093` 的生产路径。保留主线科学场前缀、面元质心、FW-H 预检、时间序列、区域绑定和断点扩展。外部调用者注意 LBM3D 构造接口需要传入 PhysicsParameters。同步迁移了 P5 双转子测试程序。保留两个 SDK 单块接口，移除 17 个生产研究文件及相关实现、专用测试和脚本。旧曲面研究记录保留供追溯。
2. **数值与数据流**　A5 五个核心文件与冻结清单相符。显式 Cs=0 和默认分子路径具有相同的 AA 数据，但保留不同的模型身份。同格反射使用旧标记，格面插值明确写入 shifted_centered_v1。三个签收初态的四步示例单独安装到 `share/exaflow/ChannelWMLES/W22`。旧 Re5200 流程仍走同格反射。未修改冻结的期望结果。
3. **并行与资源**　Release、SM70、FP32 分布存储、FP64 运算、主机暂存 MPI。只使用 GPU 0、1，各项串行调度。CPU 开启基准案例。生产关闭测试钩子，T84 独立构建开启钩子的程序。壁面对象仅在指定平壁模型时构造，默认路径不创建平壁边缘交换计划。此结论来自代码审查，未测新增通信字节。CMake 检测系统 HDF5 包装器时有并行属性不一致警告，缓存 HDF5_IS_PARALLEL 为 TRUE，实际链接 1.14.6 并行静态库，程序含 H5Pset_fapl_mpio，双卡 MPIO 写读通过。
4. **交付**　独立编译、安装三项运行程序。CPU 和 CUDA 安装头消费端分别构建 caseio、CPU 前处理、GPU 区域和观察器目标。修正基准案例安装缺文件和 CPU_AMREX 指向 CMake 配置目录时的 EB2 头查找。针对仅变更接口的五个额外合力、缓冲、反射测试目标完成编译，未跑这些目标的物理矩阵。检查选测规则后，仍需人工核对的路径均为已删除项。

## 已运行的验证

| 项目 | 结果 |
|---|---|
| 基础检查 | 169 项审查单测、风格、模块边界、安装头依赖和差异空白检查通过。Smagorinsky 14 个单格样本、Spalding 契约、四组输入校验、T17 末态 10 项通过。 |
| 冻结版短轨迹 | TGV 192³、256³ 各两种模型和 H48/L7、H35/L4 正反初态的第 4 步，加上 H35 第 3 步，共 8 个 AA 摘要匹配。H35 由冻结版单卡第 3 步经集成版双卡第 4 步回到冻结版单卡第 5 步，与直算相符。 |
| T75、T77、T84 | 单层及分层奇偶步、模型身份、损坏和不完整断点、分区重映射通过。T77 采用 16³、MPIO、2 写 1 读、1 次，核对恢复数据。T84 采用两种网格、0～6 步，复核生产探针、观察器、预检和 2→1 恢复。 |
| 联合用例 | 48×16×24 通道，5 步。默认与零系数、同格反射续算、格面插值加 FW-H 及平面和体场。开关输出前后 AA 逐位一致，1→2 续算后第 5 步状态及 5 帧 FW-H 一致。剖面与剪切输出存在，平面和体场的 XDMF、HDF5 成功发布。错误模型参数和缺失或多余扩展均拒绝。 |
| 普通固定 STL | T73 静压及正反向推进各 20 步，3,714 面元。静压最大绝对误差 6.21×10⁻¹⁰，静载最大绝对值 5.55×10⁻¹⁷，镜像压力最大差 7.77×10⁻¹⁶。力和力矩通过原门槛。曲面 WMLES 旧配置拒绝测试通过。02、05 块按解码器白名单审查，未用历史研究包实测。 |
| FW-H | P3 归档和预检、P4 固壁与可穿透面混合恢复、P5 安装交付短测通过。P5 区域测试使用独立测试驱动，含 2,626 面元和错误配置拒绝。双转子联合驱动仅编译。 |

## 复核入口

下列命令从仓库根目录执行。CPU 和 GPU 分别指向前处理与生产构建目录，VERIFY 为钩子构建，BIN 为候选安装的 bin，FROZEN 为 20261219 发行包 runtime，OUT 为新的空目录。生产和验证程序须使用一致的依赖与精度。

```sh
export CUDA_VISIBLE_DEVICES=0,1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LBM3D_LAYOUT="$BIN/lbm3d_layout"
pre="$BIN/exaflow_preprocess"
exe="$BIN/exaflow"
writer="$CPU/lbm3d_preprocess_contract"
solver="$GPU/lbm3d_solver_contract"
sha256sum -c Benchmarks/ChannelWMLES/A5_20261218.sha256
python3 -B "$FROZEN/check.py" "$BIN" --cross "$FROZEN/bin"
python3 -B Tests/Core/T75_checkpoint.py "$writer" "$solver" --two-gpu
python3 -B Tests/Core/T84_step_observer.py "$pre" "$exe" "$VERIFY/exaflow" "$OUT/t84" --quick --two-gpu
python3 -B Tests/Preprocess/T73_eb_reversal.py "$writer" "$solver"
python3 -B Tests/FWH/check_planar_les.py --preprocess "$pre" --solver "$exe"
python3 -B Tests/FWH/check_p3_archive.py --preprocess "$pre" --solver "$exe"
python3 -B Tests/FWH/check_p4_mixed.py "$pre" "$exe"
python3 -B Tests/FWH/p5/check_delivery.py --preprocess "$pre" --solver "$exe" --owner "$GPU/fwh_region_case"
```

## 后续门槛

M3 优先复用冻结长窗，按原判据复核实际剪切、剖面及收支。补查历史研究包拒绝、T67/T70、科学时间序列、ParaView 实读和 P6 回放。M4 再按相同硬件与编译条件比较单步成本、通信、寄存器、显存，演练独立部署与回退。未跑四卡、多节点或 Subfiling，未作新的性能和工程物理签收。
