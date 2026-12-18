# LES 冻结核验 · 2026-12-19

本次定版范围为 [LES 与平壁 WMLES](README.md)。从 `c630ad5e` 建立独立分支，复用同一 Source 树 `2d67f424632ed83eebb950c6d4a841abc0897f46`。本次仅变动发行说明、脚本、清单和记录。上版 `8b6b3e70` 的发行证据及重建摘要随原标签保留。

## 本次实测

|核查项|结果|
|---|---|
|输入与边界|[冻结清单](frozen.sha256)覆盖 1,624 个文件，包含生产源、构建文件、输入、验证程序和签收归档。清单自身、发行说明和结果等其余 9 个文件由源码包整体摘要覆盖。受影响脚本风格、模块边界、安装头闭包和 Tests/Reviews 下 152 项单测通过。自动选测未调度数值任务，另按交付范围执行下列专项。|
|离线构建|在本地工作站清除开发搜索路径，用解压的 AMReX CPU/CUDA、Parallel HDF5 和系统工具链从空目录构建。Release，SM70，分布 FP32，测试钩子关闭。GPU 67 步、CPU 45 步通过。两个 Ninja 清单均不引用旧依赖根目录。解压的发行依赖按 2,040 项清单和[三个库摘要](dependencies.sha256)核对。|
|安装与部署|运行包在新目录解压，[83 项校验](runtime.sha256)通过，三个程序均无缺失动态库，未引用开发目录中的动态库。以发行依赖中的 NumPy 1.26.4 和 h5py 3.12.1 复核。原安装包和旧工作树均无需参与普通启动。|
|并行 I/O|CMake FindHDF5 对 C 接口的串并行识别有警告。已确认两目标静态链接发行包内的 libhdf5.a，头文件定义 H5_HAVE_PARALLEL，两程序均定义 H5Pset_fapl_mpio。实际两进程 CPU 写包与 GPU MPIO 读写断点通过。|
|数值与回退|[解压版结果](AA.txt)覆盖 H48、H35 原组与反号，TGV 192³、256³ 的 laminar 和 Smagorinsky。共七条四步轨迹及 H35 原组第三步，八个 AA 摘要与 W2.2 C 版[预期值](expected.json)一致。Peer 为原冻结版。H35 原版 1 卡第 3 步 → 新版 2 卡第 4 步 → 原版 1 卡第 5 步，状态均与对应连续推进一致。|
|集成与拒绝路径|[T17 十项状态检查](T17.txt)通过。固定 STL 新旧前处理与求解器交叉读写，核对 AA、质量、载荷、表面与截面数据。旧曲面壁面模型、采样和保护输入以及 02、05 研究块均按预期拒绝。|
|长期证据复算|[归档复核](review.txt)通过 A5 五个文件校验、TGV 45,838 步和 24 组谱的复核。W2.2 三条通道的剖面与统计裕量重算文件逐字节一致，最小裕量分别为 3.797、3.322、3.232 个百分点。|

## 复用与限制

- 复用同一维护源码的 [CPU、GPU SDK 链接与旧头拒绝测试](../../Tests/Reviews/les_cleanup_20261218/followup.txt)。安装页的脚本验证范围见[维护说明](../../Tests/Reviews/les_cleanup_20261218/README.md)。
- 物理依据仍为 [W2.2 签收记录](../../Benchmarks/ChannelWMLES/w22_20261217/README.md)。短验用于判断已有证据是否适用。未重新推进长期窗口，保留 64³、128³、H25 和 H32 等原有限制。平壁签收配置必须使用 `wall.reflection = shifted_centered`。
- [原 C 版并行与性能记录](../../Benchmarks/ChannelWMLES/parallel_20261217/README.md)仅供参考。本轮最多两卡，未复测计时、寄存器、峰值显存、四卡、多节点或其他平台，未进行全项目定版。固定 STL 测试范围为普通反射。曲面 WMLES 继续暂停。
- 归档与短验使用[复现脚本](reproduce.sh)。以下为补充核查命令，在 Git 恢复的源码根目录运行。T17 使用离线重建的 GPU 构建目录，需预先设置发行依赖的 PYTHONPATH 和相应的开发工具。

```bash
git diff --exit-code c630ad5e HEAD -- Source cmake CMakeLists.txt Examples Benchmarks Tests
git rev-parse HEAD:Source
sha256sum --quiet -c Release/LES/frozen.sha256
python3 -B Tools/check_module_boundaries.py
python3 -B -m unittest discover -s Tests/Reviews -p 'test_*.py'
gpu=../rebuild/build/gpu
cmake --build "$gpu" --target lbm3d_final_state_contract -j 3
CUDA_VISIBLE_DEVICES=0,1 python3 -B Tests/Core/T17_final_state.py "$gpu/lbm3d_final_state_contract" ../state --only state
```
