# 用户配置与运行包验证 · 2026-12-12

## 范围

验证 `--config`、`--check-config` 和 Runtime 安装组件。前处理用户接口覆盖单层均匀场，求解用户接口覆盖运行控制与分组探针。既有 AMReX 案例仍直接使用原入口。本次未改数值内核、案例包格式、Halo 或层间调度。

从本地工作树单独同步源码和模板，含工作树已有的 STL 改动。对构建输入逐文件核对 SHA-256，在工作站新目录中分别构建三个 Release 目标。未覆盖共享安装目录。设备为 Linux x86_64、Tesla V100 32 GB，CUDA 12.2、架构 70、Open MPI 4.1.2、AMReX 26.11、FP64 运算。

| 构建 | AMReX_DIR | LBM_DISTRIBUTION_FP32 | LBM_ENABLE_TEST_HOOKS |
| --- | --- | --- | --- |
| CPU 前处理 | `/home/hanbo/workspace/LBM/deps/amrex-26.11-cpu-omp-install-20261209/lib/cmake/AMReX` | ON，前处理不存分布函数 | OFF |
| CUDA 生产 | `/home/hanbo/workspace/LBM/deps/amrex-26.11-install-3d/lib/cmake/AMReX` | ON | OFF |
| CUDA 验证 | 同上 | ON | ON |

## 生产入口

用 [user_config.py](user_config.py) 对安装后的程序和模板运行，得到 `USER_CONFIG_PASS`。复现命令中的路径均相对源码根目录。

```sh
python3 Tests/Core/user_config.py runtime/bin/lbm3d_preprocess runtime/bin/lbm3d \
  --template runtime/share/lbm3d/UniformFlow
```

- 检查 2 rank 预检不写包、不输出探针或正式记录。错误输入覆盖拼写、重复、错阶段、非有限数、失效停止条件、网格尺寸、边界组合、速度模、探针字段、越界点和输出冲突。已存在的案例包和探针结果拒绝覆盖。
- 2 rank 生成 V7 包，1、2、4 卡推进 105 步，三个探针每 10 步一次，共 30 行数据，最后时刻为第 100 步，CSV 逐字节一致。另测仅侧向远场的 V9 包、分块默认值、按模拟时间停止和生效记录。
- 合并安装目录的两份程序与测试用安装程序逐字节相同。解压归档后，按手册用 2 rank 生成 16 块的 128 × 64 × 64 网格，1 卡推进 100 步。复用案例包将 ν 从 0.06 改为 0.03，两次均输出 30 行数据。第二次日志显示 ν = 0.03、τ = 0.59。
- 在该样例中，求解预检设置主显存池初始预留为零后，AMReX 报告的 The Arena 最大分配量由 24,375 MB 降至 30 MB。该数值仅描述这次预检的主显存池，未统计进程总显存。
- Runtime 归档 SHA-256 为 `ee7b0606a399eded6a3b0dc76dc7a83c07f2856f0d469cc7a0e5219c9aaf705b`。使用目标机器提供的 CUDA、Open MPI、OpenMP 及系统动态库。其他 GPU 架构和跨节点环境未验证。

## 既有回归

T08 通过 1、2、4 卡短程回归。T10 通过单卡和双卡生命周期、停止条件及失败传播检查。T15 通过 1、2、3、4 rank 跨分区案例包对照和错误输入检查。T22 通过单层和分层 1、2、4 rank 探针回归。风格及模块边界检查通过。两组 Python 单元测试共 102 项，100 项通过，2 项跳过。

以上验证配置、读写和调度行为。未重做球体物理验收、开放边界长程物理验证或强弱扩展测试。

## 手动稳定化审查

### 对象与基线

基线为 `8489f3d5fb994428c3f60fc421054e4f1722fb16`。本任务无后续提交、无暂存项。按任务记录审查工作树的 CMake 安装、输入模块、前处理入口、应用层、边界检查工具、用户示例与集成测试。工作树中已有的 STL、非凸几何、球体测试和相关文档改动不归入本次审查。工作站采用与首轮相同的独立目录、依赖和缓存，逐文件比对源码与输入的 SHA-256，清理并重编两端的输入库及可执行目标。后续路径修复重新编译受影响的诊断单元并链接生产和验证目标。

### 已复现并修复

| 风险 | 复现与处理 |
| --- | --- |
| 高，探针覆盖并发作业结果 | 原程序在预检后创建同名文件，结束时会将其替换为 CSV。新入口用独占创建保留临时名。关闭并检查写入后，通过同目录硬链接发布，成功再删临时名。冲突时保留原结果，失败记录不标完成。原生 AMReX 作业沿用自己的输出约定 |
| 高，配置静默截断 | 在合法前处理文本后追加 NUL 和非法重复键，原程序仍显示 CONFIG_OK。改为按广播长度传递文本，仅去掉 AMReX 添加的末尾终止符。行解析在去掉注释前检查 NUL |
| 中，双重输出通过预检 | 两组分别使用相对和绝对路径指向尚不存在的同名文件，原程序显示 CONFIG_OK。改为先取绝对路径，再按规范路径查重。输入、结果和临时路径均在根进程检查，避免为每对路径重复访问文件系统 |

### 调用链及分布式检查

- `InputSession` 通过 AMReX 初始化回调注入经过校验的参数。每个阶段只在根进程读取配置并广播长度及文本，模板分别为 612 和 554 字节，另有 1 字节终止符。每个 rank 解析相同文本。运行记录仅由根进程独占创建和刷新。没有新增逐步通信或全局等待。
- 前处理生成四分量初态。VisMF 由块所有者并行写入，包头与 Complete 的发布顺序不变。求解器从包头重建几何，按本次 DistributionMapping 分布式读取各自初态。新参数不持久化 rank 所有权。探针完成标记只在对应写入关闭和发布成功后记录。多组文件逐个发布，不保证跨文件事务。
- AA 碰撞、19 方向、边界和层间推进未改。正向 Halo 和反向回写继续按实际相邻块、方向裁剪，使用同一交换序号与主机缓冲。Begin 发起接收及打包，Finish 等待收发与流完成后再复用缓冲。采样在完整粗步后调用 PhysicalPopulationReader，按奇偶态从本格或反方向邻格读取，解码 FP32 偏差并按 FP64 求矩。GPU 采样结束后才读取批次数据。驱动对象生命周期覆盖诊断持有的求解器引用。
- 点位仅初始化时按所有者 Scatterv，根进程收集位置和各 rank 点数。采样值按时间批次 Gatherv，零点 rank 以零计数参与。单组上限 65,536 点、4 个字段、最多 64 个时刻，值缓冲按 8 MiB 限制，根进程汇聚和重排数组各至多 8 MiB，另有局部缓存、点位和 O(rank 数) 元数据。三点四字段、十个时刻的有效值共 960 字节。无整场汇聚或落盘。

### 四卡复核

2 rank 前处理，4 rank 对应 4 张 V100。用同一 V7 包分别运行原生 `package.mapping_detail=1` 和用户模板，100 步的 CSV 逐字节一致。由原生实测块归属与包头重建 D3Q19 逐方向相邻格交叠，核对 rank 0 的运行日志计数。以下通信量为几何核算，时间与 RSS 来自用户模板各进程的 GNU time。

| rank | 块 ID | 探针数 | 每步 Halo 单向字节 | 进程总秒数 | 峰值 RSS KiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | 0,1,4,5 | 0 | 203776 | 1.92 | 686636 |
| 1 | 8,9,12,13 | 1 | 203776 | 1.94 | 686636 |
| 2 | 2,3,6,7 | 0 | 203776 | 1.92 | 686528 |
| 3 | 10,11,14,15 | 2 | 203776 | 1.94 | 686260 |

每 rank 4 块、131072 格、2 个接触 x 边界的块，格点与通信量最大值／平均值均为 1，无空闲流体 rank。每步与 3 个对端各交换一条消息，分量数分别为 40704、10112、128。探针工作量最大值／平均值为 2.67，两个 rank 没有本地点，仍参与归集。主显存池各 rank 最大使用量 42 MB。此次无细层、Surfel 或吸收区。另用生产程序在 T22 的 V10 两层包运行 4 粗步、8 细步，密度、速度和仅细层三组 CSV 与四卡原生输出逐字节相同。

### 复测与结论

命令中的 `src` 是同步的工作树，`cpu`、`prod`、`hooks` 为上表构建目录。安装消费者从独立复制的测试目录运行。修复仅涉及程序入口和内部诊断，修复后再次安装，比对确认两个后端导出库、CMake 配置和公共头文件均未改变。

```sh
# 每个后端分别设置 mode 和对应的 AMReX_DIR，CUDA 后端另传架构 70
cmake -S review/PackageConsumer -B review/$mode-consumer \
  -DLBM3D_DIR="$PWD/$mode-install/lib/cmake/LBM3D" -DAMReX_DIR="$AMReX_DIR" \
  -DCMAKE_CXX_COMPILER=/usr/bin/c++ ${cuda_args}
cmake --build review/$mode-consumer -j8
ctest --test-dir review/$mode-consumer --output-on-failure

python3 src/Tests/Core/user_config.py review/runtime/bin/lbm3d_preprocess \
  review/runtime/bin/lbm3d --template review/runtime/share/lbm3d/UniformFlow
python3 src/Tests/Core/T22_probe_series.py cpu/lbm3d_preprocess hooks/lbm3d "$PWD/review/t22"
python3 src/Benchmarks/TGV3D/T08_gpu_smoke.py hooks/lbm3d \
  --preprocess cpu/lbm3d_preprocess "$PWD/review/t08"
```

- **已收敛**　安装消费者 CPU 2/2、CUDA 10/10，用户配置集成、T22、T08 均通过。双 rank FIFO 点表在预检后、打开输出前注入临时名和最终名冲突，两次均按预期失败，竞争文件内容不变且没有成功记录。配置 NUL、相对与绝对目标别名以及临时路径别名均已拒绝。模块边界、风格、diff 空白检查通过。Python 100 项通过、2 项跳过。
- **复用首轮证据**　T10、T15 在审查修复前通过，未重跑。修复没有改变 Driver、案例包格式、宏观初态分布式读写或原生运行参数。没有修改碰撞与边界算法，未重跑 T24 和物理验收。
- **待验证**　未测跨节点共享文件系统吞吐、逐步计算与通信等待时间、设备总峰值或超大规模扩展。未改推进调度，未运行 SquareDuctScaling。根进程串行 CSV 在大批量监测下可能成为瓶颈，目前保留有界分批方案，目标机器增加探针组或采样频率时应测写入耗时。使用新输出保护前须确认目标文件系统支持同目录硬链接。
- 本地复核证据保存在 `runs/user-config-20261212/review/evidence/`。其中 `build-inputs.sha256` 是审查记录追加前的同步文件清单，`final.sha256` 标识复测程序和输入，`mapping.log`、`partition.py` 与 `partition.json` 可复核分区。修复后本地验证归档 SHA-256 为 `7ff66ce390ed7e17d075525c9342930ab5e04685876e8e2b44e4b0bc11a8cf14`。首轮归档未含这三处修复。
