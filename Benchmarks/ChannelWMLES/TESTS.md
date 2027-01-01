# 湍流与 WMLES 测试选择

从仓库根目录运行。A5 输入检查可按[增量测试规则](../../Tools/regression_selection.md#夹具与配置检查)显式并发，默认单卡。CPU、GPU 分别指向含基准案例的前处理构建和关闭测试钩子的 CUDA 构建。PRE 与 SOLVER 指向同一候选的生产安装程序。各组按改动选跑。默认矩阵仍包含四卡，双卡短验显式加选项。以下示例使用已分配的两张卡，先通过 `CUDA_VISIBLE_DEVICES` 或 `LBM_GPU_MAP` 指定。单卡命令使用其中第一张。

```sh
one=$(python3 -B -c 'import os; from Benchmarks.TGV3D.rank_gpu import selected_devices; print(selected_devices(os.environ, 2)[0])')
python3 -B -m unittest Tests.Reviews.test_turbulence_reference Tests.Reviews.test_wmles_targets
python3 -B Tools/incremental_build.py "$CPU" exaflow_preprocess lbm3d_preprocess_contract
python3 -B Tools/incremental_build.py "$GPU" exaflow lbm3d_solver_contract lbm3d_spalding_contract lbm3d_smagorinsky_contract
CUDA_VISIBLE_DEVICES="$one" python3 -B Tests/Core/smagorinsky_samples.py "$GPU/lbm3d_smagorinsky_contract"
CUDA_VISIBLE_DEVICES="$one" "$GPU/lbm3d_spalding_contract" amrex.the_arena_init_size=0
CUDA_VISIBLE_DEVICES="$one" python3 -B Tests/Core/smagorinsky_inputs.py "$PRE" "$GPU/lbm3d_solver_contract"
python3 -B Tests/Core/T75_checkpoint.py "$CPU/lbm3d_preprocess_contract" "$GPU/lbm3d_solver_contract" --two-gpu --default-mapping-only
python3 -B Tests/FWH/check_planar_les.py --preprocess "$PRE" --solver "$SOLVER"
```

- 平壁、FW-H、平面及体数据联合检查采用 48×16×24 小通道，5 步。检查 AA、观察器、参数身份和扩展断点，物理复核另用 [W2.2 输入](../../Examples/ChannelWMLES/README.md)。
- A5 摘要仅适用于冻结标签 `exaflow-les-baseline-20261219`。在该标签的独立工作树根目录运行 `sha256sum -c Benchmarks/ChannelWMLES/A5_20261218.sha256`。长窗和冻结证据见[发行记录](https://github.com/EITAeroacoustics/LBM3D/blob/exaflow-les-baseline-20261219/Release/LES/README.md)。
- [原试验操作记录](https://github.com/EITAeroacoustics/LBM3D/blob/80a1fa042d6916433619aebc88c550b7b77a3ae6/Benchmarks/ChannelWMLES/TESTS.md)仅供查阅。旧曲面试验工具不再维护。现行固定曲壁的生产与验证构建分别按[曲壁复验](../CurvedWMLES/README.md#复验)执行。
