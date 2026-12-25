# 湍流与 WMLES 测试选择

从仓库根目录运行。A5 输入检查可按[增量测试规则](../../Tools/regression_selection.md#夹具与配置检查)显式并发，默认单卡。CPU、GPU 分别指向含基准案例的前处理构建和关闭测试钩子的 CUDA 构建。PRE 与 SOLVER 指向同一候选的生产安装程序。各组按改动选跑。默认矩阵仍包含四卡，双卡短验显式加选项。

```sh
export CUDA_VISIBLE_DEVICES=0,1
python3 -B -m unittest Tests.Reviews.test_turbulence_reference Tests.Reviews.test_wmles_targets
cmake --build "$CPU" --target exaflow_preprocess lbm3d_preprocess_contract
cmake --build "$GPU" --target exaflow lbm3d_solver_contract lbm3d_spalding_contract lbm3d_smagorinsky_contract
CUDA_VISIBLE_DEVICES=0 python3 -B Tests/Core/smagorinsky_samples.py "$GPU/lbm3d_smagorinsky_contract"
CUDA_VISIBLE_DEVICES=0 "$GPU/lbm3d_spalding_contract" amrex.the_arena_init_size=0
CUDA_VISIBLE_DEVICES=0 python3 -B Tests/Core/smagorinsky_inputs.py "$PRE" "$GPU/lbm3d_solver_contract"
python3 -B Tests/Core/T75_checkpoint.py "$CPU/lbm3d_preprocess_contract" "$GPU/lbm3d_solver_contract" --two-gpu
python3 -B Tests/FWH/check_planar_les.py --preprocess "$PRE" --solver "$SOLVER"
```

- 平壁、FW-H、平面及体数据联合检查采用 48×16×24 小通道，5 步。检查 AA、观察器、参数身份和扩展断点，物理复核另用 [W2.2 输入](../../Examples/ChannelWMLES/README.md)。
- A5 核心文件运行 `sha256sum -c Benchmarks/ChannelWMLES/A5_20261218.sha256`。长窗和冻结证据见[发行记录](https://github.com/EITAeroacoustics/LBM3D/blob/exaflow-les-baseline-20261219/Release/LES/README.md)。
- [原试验操作记录](https://github.com/EITAeroacoustics/LBM3D/blob/80a1fa042d6916433619aebc88c550b7b77a3ae6/Benchmarks/ChannelWMLES/TESTS.md)仅供查阅。旧曲面试验工具不再维护。现行固定曲壁的生产与验证构建分别按[曲壁复验](../CurvedWMLES/README.md#复验)执行。
