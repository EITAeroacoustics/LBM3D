# 用户配置与探针接口复审 · 2026-12-12

## 范围与接口

从远端基线 `02d5786301c9bd4f6b03d0175ee0018705ffab0a` 独立构建。仅涉及两阶段配置、应用层诊断、安装、测试和说明。未引入本地非凸几何研究提交或 STL 工作区改动。

- 用户入口见[手册](../../Examples/README.md)。预检与执行共用解析器，预检不创建案例包、运行记录或 CSV。正式执行在启动目录写生效配置和完成标志。
- 旧单组接口与分组接口重复。删除单组读入、表头分支和重复的零间隔测试。单组也用分组接口，T22 保留非法间隔和旧键拒绝测试。新 CSV 统一用 `coarse_step`。按物理时间对照仅有细层点的旧记录。
- 对配置中的嵌入 NUL、重复键、跨阶段键、未知字段、越界点和输出路径别名增加失败检查。预检后仍可能有并发作业创建文件，因此正式求解独占创建临时文件，通过同目录硬链接发布结果。共享目录须支持硬链接。失败后先确认作业状态再处理遗留临时文件。
- 清理本次试制的两个旧运行包和相应校验文件。原生 AMReX 专用案例仍有调用者，保留历史复现脚本、冻结 P1 对照及历史验收数据。交付包只含两个程序、两份手册、两份输入文件和一个点表。

## 数值与数据流

配置在启动阶段映射到现有参数，前处理按边界推导周期性，求解时仍以包头为网格与边界来源。未修改平衡态、AA 奇偶映射、碰撞、Halo 或层间时序。探针保持最细有效格采样和粗步时钟。105 步均匀流、间隔 10、3 个点共 30 行数据，逐项检查密度及三分量速度误差小于 1e-6。未新增常驻宏观场或全场输出。

## 并行与资源

启动由 I/O rank 读取配置后广播文本。路径检查、记录和点表校验由 I/O rank 执行，配置和路径元数据随组数、点数增加。场数据仍按实际块所有权分布读写，探针复用原有分批汇聚。单组最多 65536 点。大量组和大量小文件仍可能受根进程及文件系统吞吐限制，部署到多节点前需按目标规模复测。

## 验证环境

工作站单节点，4 张 Tesla V100 32 GB，CUDA 12.2、系统 Open MPI 4.1.2、AMReX 26.11，独立 Release 构建。用校验和同步并核对源码。CPU 前处理开启 MPI/OpenMP，每 rank 一个线程。CUDA 架构 70。三套缓存均为 `LBM_DISTRIBUTION_FP32=ON`。CPU 和生产求解器关闭测试钩子，回归求解器开启。

- CPU AMReX 位于 `/home/hanbo/workspace/LBM/deps/amrex-26.11-cpu-omp-install-20261209/lib/cmake/AMReX`。
- CUDA AMReX 位于 `/home/hanbo/workspace/LBM/deps/amrex-26.11-install-3d/lib/cmake/AMReX`。
- [外部安装工程](../PackageConsumer/)独立配置、编译和 CTest，CPU 2/2，CUDA 10/10。
- Python 单元测试中 TGV3D 17 项通过，RefinedSphere3D 83 项通过。两项依赖外部 L5 基线和 T41 审计数据的测试按条件跳过。
- [生产配置测试](../Core/user_config.py)使用解包后的程序和模板通过。覆盖 V7/V9 写包、预检无副作用、默认值、输入失败、按步数和模拟时间停止、1/2/4 卡逐字节一致及临时文件和最终文件并发冲突。补充手册后再次解包比对，程序和模板字节不变。

运行包 `lbm3d-user-config-linux-x86_64-sm70.tar.gz` 的 SHA-256 为 `05cfd2b9f30cb6dde03733bd2e55a6881f4fe660d39dca43855e0055d123c249`。运行包在本地交付，Git 只保存源码、示例、测试和文档。

## 回归与复现

- T08 通过单卡 0 步及 1/2/4 卡 10、11 步检查。T10 的 34 项生命周期检查通过，包括停止条件与跨 rank 失败传播。
- T22 通过单层和两层 1/2/4 卡采样、AA 奇偶终态、仅细层点、跨缓存批次和非法输入检查。V10 的 4 卡配置文件运行完成 4 个粗步、8 个细步，密度、指定顺序速度和仅细层点三组输出分别与原生输入逐字节一致。
- 在解包模板中将 x 改为周期并删除开放面参考密度。2 rank 预检推导出三轴周期，未写包。正式前处理生成 V4 及 Complete，两个进程的主机峰值为 49324 和 46628 KiB。

下列命令从源树根目录运行，假定构建目录为 `cpu` 和 `hooks`，运行包已解压为 `runtime`。使用全新临时目录保存本轮结果，复核后仅保留日志、标量和探针。

```sh
work=$(mktemp -d)
export OMP_NUM_THREADS=1
python3 Tests/Core/user_config.py runtime/bin/lbm3d_preprocess runtime/bin/lbm3d --template runtime/share/lbm3d/UniformFlow
python3 Tests/Core/T22_probe_series.py cpu/lbm3d_preprocess hooks/lbm3d "$work/t22"
python3 Benchmarks/TGV3D/T08_gpu_smoke.py hooks/lbm3d --preprocess cpu/lbm3d_preprocess "$work/t08"
python3 Tests/Core/T10_lifecycle_contract.py hooks/lbm3d_lifecycle_contract "$work/t10" --second-gpu 1
python3 Benchmarks/TGV3D/T15_case_package.py cpu/lbm3d_preprocess hooks/lbm3d "$work/t15"
```

## 交付判定

T15 的 V4 跨 rank 读包、自动映射、0/2 步全场逐字节比较和错误输入检查通过。模块边界、安装头闭包、暂存区风格和空白检查通过。

均匀流模板以 2 个 CPU rank 写包、4 个 GPU rank 求解 100 步。原生输入开启 `package.mapping_detail=1`，其 2554 字节探针文件与配置入口逐字节一致。按包头网格和实际所有权复核，每 rank 有 4 块、131072 格和 2 个 x 边界块，格点最大值与均值之比为 1。按 D3Q19 跨 rank 方向计，每 rank 每步发送 50944 个 FP32 值即 203776 字节，rank 0 与 Halo 日志相符。探针按 rank 分布为 0/1/0/2，未持有探针的 rank 也参与正确发布。主机峰值 686260～686636 KiB，AMReX 主 Arena 峰值用量各为 42 MB。各进程端到端 1.85～1.88 秒，包含初始化及退出。

本轮未变更推进内核和分布式场读写格式。未测纯推进强弱扩展、多节点共享文件系统吞吐和球体物理精度，以上数据只用于核对该算例的负载、资源与结果。
