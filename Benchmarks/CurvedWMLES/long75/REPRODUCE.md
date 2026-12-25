# 球体长时程复验

生产程序为曲壁分支 `19b69947` 上一轮接入的 Release 版本，关闭测试钩子。程序 SHA-256 为 `ad1f3e6a7b4a206c50545d92f8cfe834116f16b9444746df66f259eb26454243`。源文件摘要见[接入验证](../evidence/production-j.json)。本轮没有改求解器和 J 算法。

工作站使用已有 AMReX 26.11、CUDA、MPI、HDF5 Subfiling 环境。运行根目录为 `curved-wmles-19b69947.6oXIVUdh`，本轮子目录 `j-production-long50` 同时含首段及后续加密采样段。每个算例使用单进程、单张 Tesla V100 32 GB，两条队列分别使用可见卡 0、2。初始几何 STL 的 SHA-256 为 `7c5729ae6e1abae4b91c9a660be048bcaebd130f147c9e35e19420f77220e65e`。各包以 Header 与 Manifest 摘要核对，见 [audit.json](audit.json)。

## 数据准备

`ROOT` 下需要 `gpu/exaflow`、既有四层匹配球体包 `d48/package`、`d72/package`、`d96/package` 以及项目源码 `src`。球心 (96,96,96)，半径 6。三个包共用物理域、STL 和加密覆盖范围。粗层步长为 2、4/3、1，最细层分别为 0.25、1/6、0.125。x 方向速度入口与密度出口，y、z 周期。入口速度 0.1，初始尾迹扰动参数 0.01。使用原布局及[匹配输入生成器](../fixture.py)。如有原始 J 独立验收记录 `ROOT/j-accept-19b69947/final`，归约阶段会同时对照前 25 个对流时间的载荷和五次切格快照。

## 在新目录复跑

在上述环境中给出绝对路径 `ROOT` 和 `B`，后者指向本目录。以下是等价顺序。实跑时每个壁面律在自己的三档首段全部完成并释放 GPU 后启动自己的续算队列。两个阶段的每份输出都使用独立目录。每张卡同一时刻只运行一个求解进程。请按实际分配设置两张不同设备。

```bash
set -euo pipefail
export ROOT B
export PYTHONPATH="$ROOT/src/Benchmarks/RefinedSphere3D:$ROOT/src/Tests/Preprocess:$ROOT/src/Benchmarks/TGV3D:$ROOT/src/Tests/IBM:$ROOT/src"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export L="$ROOT/new-long75"
mkdir "$L"
cd "$L"
python3 "$B/points.py"
run_law() {
    bash "$B/launch.sh" "$1" "$2"
    bash "$B/extend.sh" "$1" "$2"
}
run_law 0 spalding & a=$!
run_law 2 pge & b=$!
wait "$a"
wait "$b"
python3 "$B/reduce.py" {spalding,pge}-{48,72,96}{,-more}
```

`points.py` 以 V24 流体几何生成最细层所有正体积切格的格心点和体积、质心表。生产探针按格心定位后返回相应切格的宏观量。续算启用独立的 dense 探针组和新输出文件，保留第一段的 cuts 记录。两段不重复计入连接点。

## 归约与作图

`reduce.py` 逐帧验证粗步与细步编号、点和格索引、面元归属、面积、静压投影及积分与日志的一致性，按全局格索引与 EB2 几何对齐。仅读取已发布数据。每段生成一个 NPZ，含逐粗步载荷和极值、各采样时刻的分环量、核对指标及原始数据摘要。可将 12 个 NPZ 拷到分析机的同一目录。用独立的空目录存放新报告。归约需要项目 HDF5 读库，汇总需要 NumPy，画图使用 pandas、Matplotlib 和中文字体。

```bash
python3 "$B/summarize.py" "$L"
python3 "$B/late.py" "$L"
python3 "$B/plot_results.py"
```

表格采用无量纲量。时间区间左开右闭。`peak_ma` 为同步粗步的最高 Ma，`peak_cut_ma` 仅为探针样本的最高值。`jr_rms` 是体积加权径向动量均方根，`signed_jr` 是有符号均值。`cd` 取逐粗步平均反力，`cd_std` 为该时序的总体标准差。`cd_negative` 为负轴向反力步占比。`cd_probe_times` 和 `cd_wall_times` 为稀疏抽取同一载荷序列的对照。

分环表的 `cp` 和 `pressure` 分别为同步切格探针静压系数及该环的轴向积分贡献。`wallcp`、`wallcn` 使用同一组最后细步面元响应，分别为密度静压和法向动量交换力除以面积与来流动压。`static`、`normal`、`shear`、`total` 为各环面元快照的轴向力系数贡献，列名前缀 `cd_` 表示各环求和。`cd_remainder` 为快照总力扣除法向力和切向摩擦后的余量，包含离散各向同性压力的斜向贡献。面元快照与整粗步平均载荷不同步，不能将两套量强制配平。没有对计算域施加任何收支修正。

`changes.csv` 以相同的球面环带权重计算不同网格或两律的差异。角度列为环带中点。`sampling.csv` 用最后一段的密集序列按原稀疏间隔重新抽样，`original_stride` 保持原来绝对时刻的相位，`min_phase` 和 `max_phase` 枚举全部可能相位，仅用于估计时间抽样敏感性。
