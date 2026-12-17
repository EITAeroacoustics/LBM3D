# EITFWH 三维时域与频域后处理

项目 CPU 构建生成 `lbm3d_post`，运行只依赖 CPU MPI 与 Parallel HDF5。按[用户示例](../Examples/FWH/README.md)准备输入。程序直接读取静止可渗透面的 V1/V2/V3 序列，输出独立的 H5 文件，不改变求解器和采样接口。

~~~sh
mpiexec -n 2 lbm3d_post --check-config post.inputs
mpiexec -n 2 lbm3d_post --verify post.inputs
mpiexec -n 2 lbm3d_post --config post.inputs
~~~

三种 MPI 入口统一检查 [CSV 与时间轴预算](../Examples/FWH/README.md#观测点与资源预检)。时间轴每进程每轮最多读取 4096 帧，短尾块由空选区参与集体读。EITFWH_MEMORY 中 axis_bytes 和 csv_peak_bytes 分别报告两列读轴上限和点表解析阶段估算峰值。发布前检查新文件和临时文件名，排他创建与硬链接发布仍处理并发冲突。

所有 MPI 模式均须提供 `observer.file` 指向非空 [CSV 点表](../Examples/FWH/README.md#观测点-csv)。结果按行编号，接收点组记录 observer_id 和 position 属性。归档移交可单独运行 `--verify`，按组验证所有授权样本，忽略选面范围。校验也检查 resources.max_memory_mib_per_rank，预算不含积分与结果输出缓存。日常计算可直接运行 `--config`，逐卷验证选面数据。旧段会标记 `legacy_missing_digest`。范围和限制见[归档移交与校验](../Examples/FWH/README.md#归档移交与校验)。

### 性能诊断

- MPI 积分先对原始密度和速度做物理量检查并计算归档校验值，再在同一四分量缓存内生成质量和力源项。每批只转换新增帧，所有观测点和频点复用。跨段先核对面元身份、面积、质心和法向，再重排源项历史。频域仍不传输历史。串行验证入口继续接收原始样本。
- 各点传播时延的最小值取负后与最大值一起归约。每面每次建立接收窗仅需一次归约。执行前的资源预检和实际积分分别建立窗口，避免长期驻留所有面的所有点。每点增加两个 FP64 暂存值，时域取消每面元五项历史环。
- EITFWH_RUN 的 total_s 是根进程从进入 Run 到检查完成或结果发布的时间，包含 open_s 及 plan_s。EITFWH_SCALE 按面报告各进程最大阶段耗时及部分均值。geometry_s 包含顶点读取，sample_read_s 是样本读取，integral_s 包含源项转换，output_s 包含结果建表、归约和写出。h5_writes 是逻辑集体 H5Dwrite 次数。各阶段峰值可能来自不同进程，不可直接相加。详情见 [R3 工作站记录](../Tests/FWH/R3_scaling.md)。

### 计算和存储

- [程序入口](Post.cpp)选择 `post.module = eitfwh`。从末段 Complete 开始，对每个祖先仅使用子段授权的卷前缀。预检不写文件，逐卷核对身份、布局、绝对步与时间。不扫描全部瞬时场，执行中校验采样值。每张面独立积分。生产入口对每个观测点和每张面做三维外点判定，并在创建临时结果前完成[工作内存和输出容量预检](../Examples/FWH/README.md#观测点与资源预检)。串行 Python 对照仅供数值验证，不承担生产预检。
- [读取与分区](Series.cpp)按面元连续行均分，读取所属面元的完整有向顶点环及所需坐标。按键分布式检查稳定 ID 和共享边。跨段按实际行序核验 surfel_id、面积、质心和单位法向。相同行序无需重排。换位时仅迁移需要的差分历史，频域不迁移历史帧。身份、边和历史交换按全局一致的轮次分批，各进程随后按新布局集体读取。单批采样数据过大时仍需减小 input.batch_frames。
- EITFWH_SCALE 逐面报告本地对齐和重排的段界数、跨进程发送字节数、分轮上限实测值、顶点读取与重排时间。history_bytes 包含目标行号，sample_bytes 是所选面瞬时场的逻辑读取量。详情见[S5 回归](../Tests/FWH/S5_rebind.md)。
- [时域核心](Farassat.cpp)复用 EITFWH 的源项、传播时延、厚度和载荷项。使用原始惯性系速度和矢量来流，p′=(ρ−ρ₀)/3，忽略黏性和四极子体积分。默认离线四阶中心差分。逐批保留所需的源历史与未到齐的接收时段。每个观测点的有效时间块只归约至其写入进程，所有进程参与 HDF5 集体写入。
- 时域结果文件格式标识 LBM3D_EITFWH_TIME，layout_version=1，与采样 V1 分开版本管理。根属性记录输入身份、参考量、时间步、derivative 和 complete。每个 /面名/观测点编号 下有 time、p_thickness、p_loading 和 p_total 四条无量纲 FP64 序列。文件完整关闭后通过硬链接发布。时域需留足源历史，频域使用全部时刻。输入异常会终止整个 MPI 作业，遗留的 .partial 不可用。
- 当前仅验证静止介质及正 x 来流，其他亚声速方向的计算使用同一矢量公式，尚未完成旋转等价性验证。静态几何和源数据按面一张接一张处理。压力缓冲随观测点数和传播时差增长。移动面、多节点共享存储与工程噪声验收未包含在本轮。

### 生效记录

按[生效配置与错误定位](../Examples/FWH/README.md#生效配置与错误定位)核对预检和实际运行。新版时域和频域结果在根属性 `effective_config` 保存 `EITFWH_EFFECTIVE` 后的文本，路径采用双引号。该属性为可选补充，旧文件可能没有，结果布局仍为版本 1。逐面和逐点数据及频格以结果中的实际分组和数组为准。交付时同时保留输入、CSV 和日志，注意记录中含用户路径。只读校验输出的授权摘要描述读取范围，校验结论以程序成功退出为准。

### 时间差分选择

Farassat 1A 需要源项的一阶时间导数。若光滑离散源可写为 Sₕ=S+h²E+高阶项，采样间隔 Δt 与 h 同步缩小，二阶中心差分含 h²E′ 和 Δt²S‴/6 两项主误差。四阶中心差分压低后者，前者仍在。接收时间的线性分配也保留二阶误差。高频抖动下不能假定误差随时间光滑。[静止介质](../Tests/FWH/Pulse.md)和[正 x 均匀来流](../Tests/FWH/ConvectedPulse.md)的球形脉冲验证按[四级指标](../Docs/FWH/history/EITFWH独立声学后处理规划.md#六联合收敛四级指标)报告全部支撑格心、传至质心的传播误差、纯插值与总采样误差及接收声压。[双层 AMR 验证](../Tests/FWH/AMRPulse.md)另检验声波穿过层间界面后的时域波形及复谱，积分面和全部采样支撑均位于未覆盖的 L0。

| 设置 | 求导所需前/后帧 | 白噪声标准差放大系数乘 Δt | 正弦导数幅值损失不超过 1% 时的最小整数点数/周期 |
|---|---|---:|---:|
| central2 | 1 / 1 | 0.707 | 26 |
| central4，默认 | 2 / 2 | 0.950 | 9 |

白噪声系数是[模板](Farassat.H)系数的二范数，假定各帧独立同方差。对正弦信号，令 θ=2πfΔt，二阶与四阶导数增益分别为 sinθ/θ 和 (8sinθ−sin2θ)/(6θ)。1% 只衡量求导项，不能作为声压精度保证。采样非常密、记录很短或噪声较强时可选 central2。高频已混叠时两种差分都无法恢复信号。

令前后帧数为 b、a，N 为输入帧数，传播时延跨度除以 Δt 后向上取整得 D。接收时间原点为首帧时间加最小时延，输出索引从 b+D 到 N−1−a。没有共同有效窗时拒绝计算。跨卷和续算边界不重新启动差分。

### 本地验证

工作站测试只使用 GPU 1 生成流场。后处理采用 1、2 个 CPU MPI 进程。用[一体化测试](../Tests/FWH/check_eitfwh.py)复现时，在下方的验证命令末尾加 `--post build-eitfwh/lbm3d_post`。独立构建须指定 MPI 和并行 HDF5，可传入 `-DHDF5_ROOT=/path/to/parallel-hdf5`。

[测试结果](../Tests/FWH/eitfwh_post.json)覆盖两种中心差分模板、批长 1 与 16、单进程和双进程。最大压力分量差 3.49×10⁻²¹ 以内。省略差分键与显式 central4 的所有数据集逐位相同。真实推进的平面波在第 24 步断点恢复，测试中反转子段球面行序，至第 48 步的输出与连续模式最大差 3.39×10⁻²¹。另验证坏时间轴、缺卷、非物理值、无效参数和禁止覆盖。CPU 安装包解压后完成 108 帧均匀流示例，最大总声压绝对值 6.03×10⁻¹²。

[抽帧比较](../Tests/FWH/HISTORY.md#compare_derivatives)从同一份 160 帧解析单极子数据按整数间隔取值。在每个观测点仅比较两种方法的共同有效窗。按各点接收时间拟合基频，取四面两点中最大的幅值相对偏差。[逐点记录](../Tests/FWH/derivatives.json)包含相位和波形 RMS。

| 每隔本层步数 | 每周期点数 | 二阶中心 | 四阶中心 |
|---:|---:|---:|---:|
| 1 | 27.71 | 2.87% | 2.07% |
| 2 | 13.86 | 6.29% | 3.26% |
| 3 | 9.24 | 11.91% | 5.57% |
| 4 | 6.93 | 19.60% | 9.64% |

这些数据衡量从制造解析场到观测点的误差，未包含 LBM 传播误差。第一个间隔的八条信号里有两条二阶结果更接近解析幅值。总误差受到各环节相互抵消的影响。

## 直接频域 FW-H

固定面和固定观测点的传播时延在同一段内不变。程序在首批保存部分或全部观测点的 FP64 复相位，后续批次复用，仍按首个授权样本确定 DFT 相位原点。缓存按观测点、频格、进程内面元行排列，每项 16 字节，换段前释放。具体预算见[资源预检](../Examples/FWH/README.md#观测点与资源预检)，性能边界见[E3 测量](../Tests/FWH/E3_performance.md)。

[示例输入](../Examples/FWH/frequency.inputs)通过 eitfwh.bins 自动选择 frequency。无 bins 时默认 time，显式 domain 与参数必须一致。单组可省略 input.group。eitfwh.bins 指定 k，使用全段 N 帧、频率 k/(NΔt)。按[原版三维公式](https://github.com/EITAeroacoustics/EITFWH/blob/93e6c21140bcd64d339ce44d95975a86f15ec995/src/Farrasat1A.cpp#L717-L870)先构造非线性 Qₙ、L，再对源项做离散傅里叶变换。时间导数乘 iω，传播相位乘 exp(−iωτ)。不进入时域差分或到达时间插值。每批使用相对于首帧的连续序号，复数贡献可跨卷、跨分区和父段直接相加。

格式 LBM3D_EITFWH_FREQUENCY，layout_version=1。每点含 bin、frequency，以及 p_thickness、p_loading、p_total 各自的 _real 和 _imag 数组。phase_origin 为首帧源时间。采用矩形窗和单边峰值归一化，正频率乘 2/N，DC 与偶数 N 的 Nyquist 乘 1/N。Nyquist 项采用正频延拓，不能由此唯一还原连续信号相位。频域按周期延拓，非整周期会有泄漏。比较时域解时须统一相位原点、物理频率和归一化。

按批直接计算选定 DFT 系数，无需 FFTW。每进程计算量随本地面元数、帧数、选取频点数和观测点数的乘积增长，适合少量目标频点。没有实现宽带 FFT 加速、窗函数选项或逆变换。时域有效窗只适用于时域输出，频域采用全部授权样本。

### 整周期验证

[自动测试](../Tests/FWH/check_frequency.py)复用 F6 的四张面和两个接收点，另用 harmonic 模式生成每周期 28 步的单极子。168 帧、8 个 HDF5 分卷、6 个完整周期。频域取第 6 个非零频点，时域取完整有效窗中的 140 帧、5 个周期，对第 5 个非零频点按实际接收起点修正相位。

| 观测量 | 八条信号中的最大偏差 |
|---|---:|
| 直接频域相对解析幅值 | 1.566% |
| 直接频域相对解析相位 | 0.2582° |
| 直接频域相对时域 FFT 幅值 | 0.467% |
| 直接频域相对时域 FFT 相位 | 0.0903° |
| 与独立 NumPy 源项 FFT 逐项复算的绝对差 | 1.43×10⁻²¹ 以内 |
| 单进程批长 7 与双进程批长 16 的绝对差 | 1.35×10⁻²² 以内 |

[测试数据](../Tests/FWH/eitfwh_post.json)中的 mpi_post.spectrum 另覆盖奇数帧最高频点、非零起点、正 x 来流、DC、Nyquist、有意重排行序的续算、非法频点拒绝。来流测试在复制的样本中注入速度、稳态和交替密度扰动，只验证离散公式。以上结果不代表宽带工程噪声验收。

## 四阶中心差分的串行对照

下面的 Python 入口仅用于复核原有时域核心，和上面的项目程序分开使用。
本原型将[求解器的 V1 采样序列](../Docs/FWH/FW-H输入与H5输出方案.md)直接转换为观测点声压。Linux 上使用独立 C++17 计算库和 Python 3、NumPy、h5py。计算过程无 CUDA、AMReX、MPI 或 FFTW 依赖。沿用[独立读取器](../Tools/read_fwh.py)的清单、几何、分卷及父段授权规则。采样器生产代码和输入格式保持不变。

## 构建和使用

在项目根目录构建。input 指向含 Complete 的末段目录，保留获授权的父段。观测点使用与积分面相同的无量纲坐标，须位于所选闭合面之外。用户负责确认内外位置。

~~~sh
cmake -S Acoustics -B build-eitfwh -DCMAKE_BUILD_TYPE=Release
cmake --build build-eitfwh
input=analytic
python3 build-eitfwh/eitfwh.py "$input" --group wave --observer 64 16 16 --observer 16 80 16 --check
python3 build-eitfwh/eitfwh.py "$input" --group wave --observer 64 16 16 --observer 16 80 16 --output pressure.h5
~~~

省略 --surfaces 时逐张计算组内全部闭面。可加 --surfaces cube ball 选择子集。各张面互不叠加。--check 检查清单、几何、参考量和时间窗，实际积分时逐帧校验卷内容。--batch 默认每次读 16 个新样本，另保留四帧差分重叠区。信号按接收时间分配，跨卷、跨批、跨授权续算段连续累加。仅完整写入并关闭后发布单个 H5 文件，要求输出目录支持硬链接，拒绝覆盖。

原型结果根属性含输入几何身份、段号、参考量及 complete=1。每张面下按输入顺序从 0 编号，每个观测点单独保存 position、delay_range 和 first_valid_index 属性。以 /ball/0 为例，time、p_thickness、p_loading、p_total 分别为有效接收时间、厚度项、载荷项和总声压。各点及不同面的起始时间可以不同，比较时应使用各自时间轴。声压为无量纲值。

## 复现解析测试

在已有 F6 构建环境中，更新验证目标后运行。数据生成使用一张 GPU，后处理最多使用两个 CPU 进程。测试脚本使用临时目录并自动清理。

~~~sh
cmake --build prod --target lbm3d_fwh_acceptance
CUDA_VISIBLE_DEVICES=1 python3 Tests/FWH/check_eitfwh.py cpu/lbm3d_preprocess prod/lbm3d_fwh_acceptance build-eitfwh/eitfwh.py metrics.json
~~~

需要保留输入时，在工作站源码根目录创建空目录 demo，用下列步骤生成 demo/analytic。将上面命令的 input 改为 demo/analytic。

~~~sh
mkdir demo
PYTHONPATH=Tests/FWH python3 - <<'PY'
from check_acceptance import geometry
from pathlib import Path
pre, groups = geometry()
Path("demo/pre").write_text(pre.replace("unused", "package"))
Path("demo/groups").write_text(groups)
PY
(cd demo && ../cpu/lbm3d_preprocess --config pre)
(cd demo && CUDA_VISIBLE_DEVICES=1 ../prod/lbm3d_fwh_acceptance package groups 159 analytic 0)
~~~

[验证程序](../Tests/FWH/acceptance.cpp)复用 F6 第一阶段的 32³ 网格、长方体和偏心球面、整格和半格直接切割。原扫频的独立初态没有连续时间轴。本次选 λ/h=16，以 (16,16,16) 为源，按时间生成 160 个球面波相位。令 φ=k(r−c₀t)，A=10⁻⁵，p′=A cosφ/r，径向速度为 A[cosφ−sinφ/(kr)]/(ρ₀c₀r)。每帧重新初始化格心 AA，使用生产 GPU 插值和 fwh::Output 分七卷写出。外层均匀流只提供实际步号和时钟，解析场不经历 LBM 传播。

[八条信号结果](../Tests/FWH/eitfwh_monopole.json)每条 141 个有效接收样本。在各自时间轴上拟合解析相位的余弦和正弦。最大幅值偏差 2.071%，最大相位偏差 0.3554°，最大归一 RMS 约为 0.01473。测试脚本采用本算例回归界限 3%、0.5°、0.025，不能推广为工程精度保证。

[自动测试](../Tests/FWH/check_eitfwh.py)另验证批长 1 与 16 逐位一致、真实推进平面波连续运行与从第 24 步恢复至 48 步的结果逐位一致、缺卷时不发布及既有结果防覆盖。未开展工程噪声验收。
