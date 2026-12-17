# FW-H R0 候选固化与 R1 数据可信性修复

2026-12-17 · codex/lbm3d-current · b89c993be6e655edf62d6675d7ef1f3c44e4e698 加工作区候选

[审查发现](Delivery_review.md)中的三类反例已在旧程序重现，在 R1 安装版通过回归。两个候选各自从空目录配置、构建 CPU 与 CUDA Release，并安装到独立 Runtime 前缀。以源码快照和[逐文件 SHA-256](R1_candidate.sha256)识别候选。Git 基线尚不包含全部代码。本轮不提交其他工作区变更。

## 版本及运行影响

- 含 FW-H 的 V21 案例包要求子布局 3。旧子布局 2 缺少形状摘要，入口报错并要求重新前处理。旧任务请保留原程序、包和断点。新标识不用于承接原采样链。无 FW-H 的包及已发布声学归档格式不变。
- [生产端](../../Source/Preprocess/FwhPackage.cpp)以同一份描述写属性和计算标识。按稳定面元 ID 归约原有行摘要后，按键序加入带长度的文本和 FP64 数值、隐函数搜索标志。形状仅混入一次，避免偶数行异或抵消。此摘要用于发现意外改动，不能抵抗主动重写所有摘要。
- [读取端](../../Source/CaseIO/FwhPackage.cpp)在不请求预览网格时也验证描述。对长方体六面和轴向圆柱两端，按面一次归约 6 个极值，检查顶点范围。仅在初始化增加归约。球体和任意隐函数通过描述与离散几何联合摘要防止错配，不强制离散曲面与解析曲面重合。
- [序列读取](../../Acoustics/Series.cpp)区分合法空序列与缺失卷。纯验证继续检查几何、封存摘要和父段。积分入口拒绝无样本。时域以末点 FP64 间距的两倍作为多点采样间隔的保守下界，写入再逐点检查严格递增，包括批次和段边界。此界可能拒绝恰好可表示但余量不足的极端输入。直接频域没有新增时域间距约束。

## 本轮证据

| 检查 | 实测结果 |
|---|---|
| [安装版反例](check_trust.py) | 16³、24 步后续至 32 步。旧版放行长方体联合上界、单独请求下界、端盖、球半径、隐函数表达式五种改动，联合上界可运行。新版五项预检均拒绝，联合上界实际执行也拒绝，未创建采样目录。 |
| 空组与时域 | 旧 MPI 拒绝合法空组，极远点可发布。新版双读者接受合法空组，均拒绝空组质心损坏。父非空子空共 25 帧，父空子非空共 3 帧。空组积分和 x=1e17 时域预检、执行均拒绝，无正式结果。常规点时域间隔全为 1，时频域静场总压各分量绝对值低于 1e-12。 |
| [四形状矩阵](check_geometry.py)与[换分区读包](check_package.py) | 32³、块长 16、整格和半格共八面。旧版 1 进程与新版 2 进程的 168 个几何及模板数据集形状、类型和字节完全相同。另测 CPU 写读 1→4、2→1、4→2，V10、V20、旧子布局与质心损坏拒绝均通过。 |
| [安装回归](check_delivery.py) | 两版均通过单卡启动、双卡续算、父子段迁移及安装读者回读。3,584 行、9 帧，宏观量最大绝对误差 6.98491708917004e-10，面积向量闭合残差与净质量通量为 0。 |
| [S0](check_storage.py)与[S1](check_integrity.py) | 预算 5,396,280 B，差 1 B 拒绝、开卷和断点前容量下降、收尾失败无误发布。双读者、授权前缀、时间轴、行交换、几何、循环及溢出回归通过。 |
| [S2](check_seams.py)及[逐项数据](R1_seams.json) | 跨层、WLS-8、空 rank、AA 回放、断点及时频域通过。混合层 24 帧密度最大绝对差 1.7764e-15，快速组 15 帧的 8 个同步点四分量差为零。二阶和四阶时域续算差均为零，频域续算差 2.7783e-19。 |
| [跨层组合](check_composite.py) | 从解包的 R1 测试脚本运行，移除工作区 Python 搜索路径。跨三层、重分区、continue、new、二阶时域、直接频域和权重损坏拒绝通过。 |

## 复现

只在本地工作站，GPU 2、3，CPU OpenMP 2 线程。CMake 3.30.9、GCC 11.4、Open MPI 4.1.2、CUDA 12.2、AMReX 26.11、Parallel HDF5 1.14.6。工作站依赖根目录下 CPU 使用 hf/unified/amcpu，CUDA 使用 hf/deps/amrex，HDF5 使用 hf/deps/hdf5。以下命令以解包的 R1 根目录为工作目录，HF 指向上述 hf，需有 h5py、NumPy 及 MPI 环境。

```bash
set -e
export LBM_GPU_MAP=2,3 CUDA_VISIBLE_DEVICES=2,3 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
sha256sum -c Tests/FWH/R1_candidate.sha256 --quiet
flags=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DLBM_DISTRIBUTION_FP32=ON
       -DLBM_ENABLE_TEST_HOOKS=OFF -DHDF5_NO_FIND_PACKAGE_CONFIG_FILE=ON
       "-DHDF5_ROOT=$HF/deps/hdf5" "-DHDF5_DIR=$HF/deps/hdf5/cmake")
cmake -S . -B cpu "${flags[@]}" -DLBM_PREPROCESS_ONLY=ON -DLBM_BUILD_BENCHMARK_CASES=ON -DAMReX_DIR="$HF/unified/amcpu/lib/cmake/AMReX"
cmake -S . -B prod "${flags[@]}" -DLBM_PREPROCESS_ONLY=OFF -DCMAKE_CUDA_ARCHITECTURES=70 -DAMReX_DIR="$HF/deps/amrex/lib/cmake/AMReX"
ninja -C cpu -j4 lbm3d_preprocess lbm3d_post lbm3d_layout lbm3d_fwh_package_contract
ninja -C prod -j4 lbm3d lbm3d_fwh_acceptance
cmake --install cpu --component Runtime --prefix "$PWD/runtime"
cmake --install prod --component Runtime --prefix "$PWD/runtime"
b="$PWD/runtime/bin"
args=(--preprocess "$b/lbm3d_preprocess" --solver "$b/lbm3d" --post "$b/lbm3d_post")
python3 Tests/FWH/check_package.py cpu
python3 Tests/FWH/check_trust.py runtime
python3 Tests/FWH/check_delivery.py runtime delivery.json
python3 Tests/FWH/check_storage.py "$b/lbm3d_preprocess" "$b/lbm3d" --ranks 2
python3 Tests/FWH/check_integrity.py "${args[@]}"
python3 Tests/FWH/check_seams.py "${args[@]}" --trace prod/lbm3d_fwh_acceptance --output seams.json
python3 Tests/FWH/check_composite.py "${args[@]}" --ranks 2
```

R0 基线按相同生产配置构建，使用 R1 的 check_trust.py 指向 R0 安装前缀复现失败。快照仅含项目源码、构建与测试输入，不含上游依赖、运行数据或二进制。两份归档已分别解包核对。R1 清单共 390 项，已单独验证 CMake 双配置、回归脚本导入及 Ninja 构建依赖覆盖。

| 文件 | SHA-256 |
|---|---|
| FWH-R0.tar.gz | 5f5745a9b34c48c6415aeb0ca5d3011075b21a10d5e6566593af4339648f7934 |
| FWH-R1.tar.gz | fa0b6b27e759ce093990fad0df4c7a21783fa5321dd0b3f6dff0cb4081bfe364 |
| R1 安装版 lbm3d_preprocess | cc50fab84b464491fef3345dedc06e6d721d4b507eb97c1e4c152afd71e7bfa8 |
| R1 安装版 lbm3d | a7a4a89be88e91303df209e86d3aa003b7d65089068508317b2cf0280c3a9958 |
| R1 安装版 lbm3d_post | 781322bfef97d1c9f4b22ef6f237da2cbf94ad21a1f8c19a8be393430ae74fc3 |

模块边界、安装头文件闭包、改动 C++ 格式及 Python Ruff 检查通过。未改 AA 推进、碰撞、Halo 或物理模型。本轮未做多节点、长时运行、完整声脉冲收敛、正式扩展效率或工程物理验收。下一步按 [R2](Delivery_review.md)处理观测点和资源预检。
