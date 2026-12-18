# ExaFlow LES 独立冻结基线

> 当前工作树为维护版 `exaflow-les-maintenance-20261218`，见[清理记录](../../Tests/Reviews/les_cleanup_20261218/README.md)。下文的冻结清单和二进制摘要仅适用于原标签。重现原发行包时请先检出原标签。

**版本 `exaflow-les-baseline-20261218`** · 分支 `codex/exaflow-les-baseline` · 核心父版本 `exaflow-core-baseline-20261215`（`7805de27`）

[冻结核验](REVIEW.md) · [部署与回退](RUNTIME.md)

本次冻结以 [W2.2 三项限定签收](../../Benchmarks/ChannelWMLES/w22_20261217/README.md)和 [C 版生产接入](../../Benchmarks/ChannelWMLES/centered_20261217/README.md)为依据。维护和回退以附注标签为准。工程应用限于下表，原项目历史计划、脚本和对照试验不扩大签收范围。

|模块|本次保留|适用边界|
|---|---|---|
|A5 / V2|局部 Smagorinsky，默认 Δ/h=1。保留 laminar、显式 Cs=0 和参数接口|TGV Re=1600，Cs=0.10，192³、256³。64³ 历史失败，128³ 峰时误差 0.52697 超过 0.5|
|V3.1|平壁 Spalding，H48/L7，288×96×144，统计窗 110～170|MKM Reτ=587.19。低壁、高壁各自的 L7～24，y/δ 约 0.13542～0.48958|
|V3.2|平壁 Spalding，H35/L4，420×70×105，双初态分别 180～280|Lee & Moser Reτ=5185.897。两侧 L4～18，y/δ 为 0.1～0.5|

通道均为单层立方格、静止光滑双壁、x/z 周期、充分发展、固定驱动 0.000016，Cs=0.10，Δ/h=1，κ=0.4，B=5.5。**必须显式设置 `wall.reflection = shifted_centered`**。保留 C 版同格默认值以兼容历史配置。流量、实际壁面冲量 Cf、表内的平均速度和总剪切及动量闭合在签收范围内。首层精度、脉动载荷、换热、短波解析、网格无关性及其他 Re 未签收。保留 H25 超差、H32 仅筛查及 DNS 联合不确定度未知等限制。

## 版本组成和隔离

- [C 版清单](C.sha256)覆盖签收归档的 244 个 Source、cmake 与顶层构建文件。204 个与本版逐字节相同，35 个经隔离或文档调整，5 个曲面扩展文件未带入。[冻结清单](frozen.sha256)包含本版对应的 239 个文件和另外核对的 9 个基准前处理文件。两份清单用途不同。
- 核心碰撞、松弛、AA 推进、ChannelWall、WallEdge、Spalding 及平壁统计实现沿用 C 版。复核时另检验 [A5 的五项源码摘要](../../Benchmarks/ChannelWMLES/A5_20261218.sha256)。格面边带仍按分块所有权交换，保留 FP32 偏差存储和 FP64 计算。
- Source/IBM 与 Source/CaseIO 保持核心父版本。保留固定 STL、EB2 基础反射和已有内部兼容代码。去掉 C 版实验性的曲面表、保护网络、参数扩展、窗口和试验入口，应用层排除 `eb_spalding`，前处理拒绝开启曲面采样或保护。未合入 W1.2、AD/AE、C1 或 PGE-WM。曲面研究暂停。
- [部署清单](runtime.sha256)锁定交付程序、配置和脚本。C 版原程序标识见[原始摘要](../../Benchmarks/ChannelWMLES/w22_20261217/closure/binaries.sha256)。H35 的原始前处理程序另为 `9bf5fc9727997ccade21a885d273a69296ed0d852b32ac047cfb2c293c1dfa12`。原无壁前处理程序不支持 H35 的 12×2×3 域。已依据原日志选回 H35 程序生成对照。新版同一前处理器覆盖全部五种初态。

## 脱离开发目录重建

在 Linux x86_64 下将发行物放在同一空目录，先核验外部 SHA256SUMS。可直接解压源码，或从完整 Git bundle 恢复项目历史。离线依赖包包含 AMReX 26.11 两种三维 MPI 双精度安装及 Parallel HDF5 1.14.6，许可见 [notices](notices)。系统另需 GCC/G++ 11.4、CUDA Toolkit 12.2、驱动、Open MPI 4.1.2 及开发头文件、CMake 3.30.9、Ninja、Bash、Python 3.10。选择 CPU 前处理的 EB/OpenMP 版本和 GPU 求解的 CUDA 版本。归档面向 V100 SM70。

```bash
set -eu
v=exaflow-les-baseline-20261218
sha256sum -c SHA256SUMS
tar xzf "$v-source.tar.gz"
tar xzf "$v-deps.tar.gz"
export PATH=/usr/local/cuda/bin:$PATH
D=$PWD/$v-deps
export GPU_AMREX=$D/deps/amrex/lib/cmake/AMReX
export CPU_AMREX=$D/unified/amcpu/lib/cmake/AMReX
export HDF5_ROOT=$D/deps/hdf5 HDF5_DIR=$D/deps/hdf5/cmake
(cd "$D" && sha256sum -c "../$v/Release/LES/dependencies.sha256")
(cd "$v" && sha256sum --quiet -c Release/LES/frozen.sha256)
bash "$v/Release/LES/build.sh" "$PWD/build" "$PWD/install"
(cd install && sha256sum --quiet -c SHA256SUMS)
```

构建和安装目录必须新建。默认并行度 6，可设 JOBS。两个构建均为 Release，关闭测试钩子。CMake 的 FindHDF5 在本机探测 C 包装器时报告串并行判断不一致。已核对最终链接库为[指定静态库](dependencies.sha256)，头文件启用 H5_HAVE_PARALLEL，实际双进程 MPIO 写入与跨分区续算均通过。跨目录重编的二进制可能因嵌入路径不同而改变摘要，须按数值复核流程验证。

## 安装、复现与回退

预编译包解压即用，见[运行说明](RUNTIME.md)。以下命令从发行物目录运行，源码与二进制分开解压，二者包内顶层目录同名。复核使用 NumPy 1.26.4 和 h5py 3.12.1。

```bash
mkdir runtime
tar -C runtime -xzf "$v-linux-x86_64-sm70.tar.gz"
(cd "runtime/$v" && sha256sum -c --quiet SHA256SUMS)
CUDA_VISIBLE_DEVICES=0,1 python3 -B "runtime/$v/check.py" "$PWD/runtime/$v/bin"
bash "$v/Release/LES/review.sh"
```

- [实际 AA 比对](AA.txt)使用新前处理包，七条轨迹第 4 步加 H35 原组第 3 步，共八个摘要。按全局块序读取全部有效 AA 分量及奇步附加链接，消除 MPI 文件偏移差异。与原 C 版逐位一致。新程序在所测 H35 配置下可读原版匹配断点。实测 H35 的原 C 单卡第 3 步 → 新版双卡第 4 步 → 原 C 单卡第 5 步，每次续算均与对应连续推进一致。复测双向回退时向 check.py 追加 `--cross 原C版bin目录`。
- [T17](T17.txt)覆盖有效和异常状态、局部与复合指标、非有限值和负值。预处理采样、保护和求解端曲面开关三项负例均拒绝。最初的求解负例误带平壁专用反射键，先触发互斥校验，已改为单独验证曲面模型。原测试程序裸启动缺少网格，正式复测使用 T17 配套输入。
- [离线复核](review.sh)验签收归档摘要、六条 TGV 轨迹 45,838 步记录和 24 组壳谱，保留 128³ 分辨率限制。根据存档原始矩、分块统计和 DNS 参考，重算三条通道的八项指标、各层剖面和裕量，逐字节核对 profiles.json。最小裕量依次为 3.797、3.322、3.232 个百分点。未重新推进全时窗。历史采集脚本依赖当时的目录和设备号，复核入口统一用 review.sh。
- [C 版并行与成本记录](../../Benchmarks/ChannelWMLES/parallel_20261217/README.md)仅供相同算法路径参考。本版核对实际安装、单机两卡、HDF5 和短程结果，未重测三卡以上扩展、集群存储或全项目性能。未新增工程物理签收。

保留旧安装、匹配案例包和断点。切换时停止写入，把启动命令指向选定版本的绝对路径，从完整断点续算，使用新输出目录。无需重置开发树。恢复源码历史时在空目录运行以下命令。

```bash
git clone -b codex/exaflow-les-baseline "$v.bundle" restore
git -C restore switch --detach "$v"
git -C restore rev-parse HEAD
```

交付包不含旧版可执行程序。回退到旧 C 需要保存对应旧安装。旧断点的反射、层号、模型参数、精度和案例包必须与目标一致。曲面研究断点不可跨用。
