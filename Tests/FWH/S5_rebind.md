# S5　独立 FW-H 后处理跨段重排与内存

2026-12-17 · codex/lbm3d-current · [实施计划](V2_stabilization.md) · [复测脚本](check_rebind.py) · [逐项数据](s5_rebind.json)

## 结论

同一输入、相同 MPI 布局下，候选与优化前程序的时域二阶、四阶及频域输出数据集逐位一致。相同行序的段不交换身份记录或历史数据。跨分区时，频域历史通信为零。生产版、8 KiB 限额版和强制顶点点选版得到相同的输出数据集。三种构建均只使用已发布的 V3 归档。

## 方法与边界

- [跨段处理](../../Acoustics/Series.cpp)先逐行比较稳定 ID，行上 ID 相同则直接比较质心、单位法向和面积。所有 rank 就有无换位达成一致。相同行序仍执行各段的几何、拓扑和归档完整性校验。
- 换位的行用哈希分配紧凑地址，配对后向旧行拥有者返回目标 rank 和目标行号。几何从源端直接送到目标端核对。只传实际存在的 1～4 帧差分历史，本地交换直接复制。保持原历史直到置换结束，允许循环置换。后续各批按新段的连续行读入。
- 唯一 ID、边、重排目录、几何和历史共用分轮交换。每个对端先用 int64 交换记录数，按全局最大收发量确定轮数。每个对端均分记录，为取整预留空间，必要时沿环形 rank 顺序分组。空 rank 按相同次序参与。MPI_BYTE 的每轮计数和位移在 int 范围内。
- 生产构建每 rank 每方向的打包上限为 8 MiB。这个限制只约束交换暂存。ID 和边排序、旧新几何、地址表、历史副本、输入批及观测点缓存仍需内存。每次换段前释放无历史的旧读入批，时域容量超过有效历史两倍时收缩。保留单批 HDF5 读入大小检查。
- 连续顶点行用精确区间联合选择。区间数超过 256 或平均不足两个顶点时保留点选，避免大量区间合并。该阈值为实现选择，未进行跨平台调优。采样值的有限性与密度判据不变，错误消息仅在失败时构造。

## 工作站短测

单机 Release，Open MPI，Parallel HDF5，AMReX 26.11。CPU 前处理为 hf/unified/amcpu，GPU 为 hf/deps/amrex，存储 FP32，生产测试钩子关闭。仅生成归档及求解器回归使用 GPU 2、3。独立分析使用 CPU MPI，主矩阵 2 rank。GNU time 记录每 rank 最大 RSS，表中取最大值。每条运行一次，墙钟含 MPI 启动、HDF5 和发布，非独占，时间只作诊断。

32³ TGV，块长 8，0～48 步每两步采样，共 25 帧，每批 2 帧，每卷最多 3 帧。主面为半格切割的 6,144 行长方体。同组另有 252 行球面和 6 行盒面。选主面只读取 4,915,200 字节瞬时场，未读其余两面的 206,400 字节瞬时场。几何与元数据另计。

单段参考用 1 卡连续求解。同布局在第 12 步续算。换分区链在第 12 步后用 2 卡推进到第 13 步，产生零帧中间段，再以 weighted_knapsack 续算。实测 6,144 行全部换位，2,048 行跨后处理 rank。几何和采样归档均来自真实求解器。计算前删除案例包和 AA 断点。

| 布局 | 方法 | 旧峰值 MiB | 新峰值 MiB | 旧墙钟 s | 新墙钟 s | 新历史 B |
|---|---|---:|---:|---:|---:|---:|
| 单段 | central2 | 33.08 | 33.09 | 0.684 | 0.667 | 0 |
| 单段 | central4 | 33.11 | 33.32 | 0.673 | 0.689 | 0 |
| 单段 | frequency | 32.67 | 32.67 | 4.267 | 0.754 | 0 |
| 同布局 | central2 | 38.57 | 33.62 | 0.675 | 0.607 | 0 |
| 同布局 | central4 | 37.92 | 33.55 | 0.658 | 0.691 | 0 |
| 同布局 | frequency | 37.48 | 32.88 | 0.894 | 1.346 | 0 |
| 换分区 | central2 | 38.34 | 33.32 | 0.924 | 1.042 | 147456 |
| 换分区 | central4 | 38.26 | 33.19 | 0.764 | 0.760 | 278528 |
| 换分区 | frequency | 37.07 | 33.11 | 1.282 | 0.810 | 0 |

单段内存变化小，部分短测略升。跨段内存下降更明显。换分区四阶的最大 rank 峰值从 38.26 降至 33.19 MiB，约下降 13.3%。完整墙钟存在波动，未确立统一加速比。

### 交换和读取

- 换分区链累计身份与几何载荷为 353,984 B。二阶和四阶历史分别为 147,456 和 278,528 B，含每条 8 B 目标行号。按每条 8 + 32 × 有效帧数计算。频域只做身份与几何校验。独立拓扑校验另外发送 737,320 B。统计只计发往其他 rank 的记录，不重复计算接收，也不计控制报文。
- 在相同 ID 分布下按旧程序 208 B 记录和实际哈希归属推算，跨两个段界的旧重排载荷时域为 3,863,808 B，频域为 2,577,536 B。旧段和空段各有 3,104 行与哈希拥有者不在同一 rank，末段 3,080 行。时域每个段界另有一次向目标方回传。该估算排除拓扑和协议开销。
- 测试限额 8 KiB 下，二阶和四阶分别用 10 和 18 轮历史交换，四阶单方向最大轮载荷 7,752 B。另用 1 帧和 3 帧历史的四阶续算检查短窗，分别发送 81,920 和 212,992 B。
- 三段累计访问 18,962 个本地去重顶点，合计 138 个连续区间。取三种方法各自最慢 rank 耗时的中位数，点选读坐标 8.88 ms，区间读取 1.44 ms。候选重排阶段 1.76 ms，选面积分处理 73.70 ms。分项时间可能包含等待，不能相加推算全程。
- 换分区相对单段参考的最大绝对差二阶 3.11×10⁻²⁰ 以内、四阶 2.73×10⁻²⁰ 以内、频域 2.15×10⁻¹⁸ 以内。时间轴、频率轴与频点编号逐位一致。压力各分量按 5×10⁻¹⁵ + 10⁻¹¹ × 参考峰值验收。七个 CPU rank 读取六行微型面，空 rank 参与并与单 rank 对照。
- 同布局与换分区分别改动一个质心，均拒绝且无有效结果发布。另通过 check_integrity.py 的 V3 双读者损坏回归和 check_seams.py 的 AMR、WLS-8、AA、续算、声波和频谱回归。未运行多节点、实际超过 2 GiB 消息、极大进程数或工程物理验收。

## 复测

使用 Linux、GNU time、Open MPI、NumPy 和 h5py。旧版可执行文件可选。两个附加目标只供回归，不安装。标量文件中 ranks 按 rank 顺序记录 KiB 和进程秒数，profile 为生产统计，wall_s 为完整命令墙钟秒数。

```sh
cmake --build cpu --target lbm3d_preprocess lbm3d_post lbm3d_post_small_exchange lbm3d_post_points_only
export CUDA_VISIBLE_DEVICES=2,3 LBM_GPU_MAP=2,3 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python3 Tests/FWH/check_rebind.py --preprocess cpu/lbm3d_preprocess --solver prod/lbm3d \
    --post cpu/Acoustics/lbm3d_post --small cpu/Acoustics/lbm3d_post_small_exchange \
    --points cpu/Acoustics/lbm3d_post_points_only --baseline "$old" --output s5.json
```

### 测试候选 SHA-256

```text
c6834ef4b9a0fea51b9579c51ad37ea81479541e5e9428bbb1fc48eb28e95289  s5base/Acoustics/CMakeLists.txt
8b098855cf9a9aa942ece09eb4f496f824e4c64134303eaff0b4c85d613311db  s5base/Acoustics/Series.cpp
df1f048f716317677dc288b2bfe195abec5d7095c93286354767250d81e3ccf2  s5base/Acoustics/Series.H
5fe9b91f667c8c9f8a62077f83785435d79b8eda1d441676fd88e46e37fa3ce5  src/Acoustics/CMakeLists.txt
2df3e5ae3c1265adf9cbdae5370711ce795d1634e46ad47dcccf7deeb47c1ba4  src/Acoustics/Series.cpp
b0ba3a251c7a6e94ae8e0eb716df99e3c08b21294b7b024ad47fdd015e5b9033  src/Acoustics/Series.H
aed87c4931003f06ad8aeb6cecec4df20b66799ff87888bd2eb1e01454c80b7e  src/Acoustics/Post.cpp
cee16846e3bb01718472d14d07755dd8e27b025e11f11e0233ba8689115afbec  src/Acoustics/Farassat.cpp
b3f403b05169e72c20714e96d71cde925ed52925863307affae7eb34d2868a6d  src/Tests/FWH/check_rebind.py
90759c63486879c3cbf7d665cac6b99ed741924ba10628700255b8b16b38996c  s5base/old
e0bc794218c811dbef80e867b3abb3a74a418bb2362fc9ce42d51b1f62acaeea  cpu/lbm3d_preprocess
33970892f9ec2dacb5c29c44adc8cfc0c244064c2f86d9e8e6c3874d96184a7b  prod/lbm3d
ffa69be0ba7845b338c0fa06618ece7adb51702ba8bbc8ef08798cb1b9da2bd6  cpu/Acoustics/lbm3d_post
24ad9adb3ce40d786ff632055c8195dad0145118bda19b928f765be8c667b763  cpu/Acoustics/lbm3d_post_small_exchange
0e85b0286fa3349467ae447d7e7c63e31bf6b3a6610d90a10e63e970c82c3c20  cpu/Acoustics/lbm3d_post_points_only
```
