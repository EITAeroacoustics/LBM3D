# ExaFlow LES 独立冻结基线 · 2026-12-19

**标签 `exaflow-les-baseline-20261219`** · 分支 `codex/exaflow-les-baseline-20261219` · [核验记录](REVIEW.md) · [运行指南](RUNTIME.md)

基于[维护审查](../../Tests/Reviews/les_cleanup_20261218/README.md)完成后的 `c630ad5e`。原版 `exaflow-les-baseline-20261218`（`8b6b3e70`）和分支 `codex/exaflow-les-baseline` 保持原位。两个版本分目录安装。

本次冻结以 [W2.2 三项限定签收](../../Benchmarks/ChannelWMLES/w22_20261217/README.md)和 [C 版生产接入](../../Benchmarks/ChannelWMLES/centered_20261217/README.md)为依据。维护和回退以附注标签为准。工程应用限于下表，原项目历史计划、脚本和对照试验不扩大签收范围。

|模块|本次保留|适用边界|
|---|---|---|
|A5 / V2|局部 Smagorinsky，默认 Δ/h=1。保留 laminar、显式 Cs=0 和参数接口|TGV Re=1600，Cs=0.10，192³、256³。64³ 历史失败，128³ 峰时误差 0.52697 超过 0.5|
|V3.1|平壁 Spalding，H48/L7，288×96×144，统计窗 110～170|MKM Reτ=587.19。低壁、高壁各自的 L7～24，y/δ 约 0.13542～0.48958|
|V3.2|平壁 Spalding，H35/L4，420×70×105，双初态分别 180～280|Lee & Moser Reτ=5185.897。两侧 L4～18，y/δ 为 0.1～0.5|

通道均为单层立方格、静止光滑双壁、x/z 周期、充分发展、固定驱动 0.000016，Cs=0.10，Δ/h=1，κ=0.4，B=5.5。**必须显式设置 `wall.reflection = shifted_centered`**。保留 C 版同格默认值以兼容历史配置。流量、实际壁面冲量 Cf、表内的平均速度和总剪切及动量闭合在签收范围内。首层精度、脉动载荷、换热、短波解析、网格无关性及其他 Re 未签收。保留 H25 超差、H32 仅筛查及 DNS 联合不确定度未知等限制。

## 交付与独立部署

将同一版的四份发行物、README.md 和 SHA256SUMS 放入空目录。源码包包含签收数据、参考值和复核脚本。依赖包包含两套 AMReX、Parallel HDF5、NumPy 和 h5py。运行包包含 CPU 前处理器、GPU 求解器、布局工具、样例、短验输入和许可文件。Git bundle 保留新旧标签和历史，可独立恢复仓库。

在 Linux x86_64、V100（SM70）、glibc 2.35、Open MPI 4.1.2、CUDA 12.2 环境验证。需兼容的驱动和系统动态库。离线构建另需 GCC/G++ 11.4、MPI 开发文件、CUDA 工具链、CMake 3.30.9、Ninja、Bash 和 Python 3.10。工具须在 PATH 中。使用干净终端，避免加载其他 AMReX、HDF5 和 Python 环境。执行以下命令时从发行文件所在目录开始。

```bash
set -e
v=exaflow-les-baseline-20261219
sha256sum -c SHA256SUMS
mkdir runtime
tar -xzf "$v-linux-x86_64-sm70.tar.gz" -C runtime
(cd "runtime/$v" && sha256sum --quiet -c SHA256SUMS && ldd bin/exaflow && ldd bin/exaflow_preprocess)
```

仅运行时从 [RUNTIME.md](RUNTIME.md) 选取算例。无需原开发工作树。物理复核与 AA 短验使用两进程 CPU 写包，单卡求解。加上可选的上一版安装根目录后，还会验证两卡续算、单卡回退和固定 STL 交叉读写。为临时输出预留 4 GiB。不要在同一目录重复解压。

```bash
tar -xzf "$v-source.tar.gz"
tar -xzf "$v-deps.tar.gz"
export CUDA_VISIBLE_DEVICES=0,1
bash "$v/Release/LES/reproduce.sh" installed "$v-deps" "runtime/$v"
```

## 从源码离线重建

在上一步解压源码和依赖后执行。指定尚不存在的工作目录，默认并行编译 6 路。脚本校验输入、构建、安装和执行相同复核。产物位于 `rebuild/install`。编译进二进制的头文件绝对路径可能不同，重建时核对实际 AA 摘要和安装内容，原发行包另按 [runtime.sha256](runtime.sha256) 逐文件核对。

```bash
export PATH="/usr/local/cuda/bin:$PATH"
JOBS=6 bash "$v/Release/LES/reproduce.sh" build "$v-deps" rebuild
```

## 新旧版核对和回退

以下验证需要原版独立安装。示例使用本地工作站路径。H35 匹配配置的原版单卡第 3 步、新版双卡第 4 步和原版单卡第 5 步按全局块序比对。切换生产任务前停作业，保留输入、案例包、断点和输出。将启动程序路径切回原版，优先使用原版配套断点，另建输出目录。不要混用不同模型、反射、层号、精度或网格的断点。

```bash
old=exaflow-les-baseline-20261218
previous=/home/hanbo/workspace/LBM/releases/$old/runtime
bash "$v/Release/LES/reproduce.sh" installed "$v-deps" "runtime/$v" "$previous"
git clone --branch "codex/$v" "$v.bundle" restored
git -C restored switch --detach "$v"
git -C restored worktree add --detach ../legacy "$old"
```

固定 STL 保留无曲面反馈的 V23 读写。带曲面研究扩展的旧包须用原几何与布局重新前处理。不得使用曲面研究断点。已移除的单块 SDK 接口改用所有 rank 参与的 `ReadRefinedFluidBoxes`，再按本地 `box_id` 选取 `fluid_cells`，空分区也须参与。历史记录中的开发目录及命令只用于追溯。
