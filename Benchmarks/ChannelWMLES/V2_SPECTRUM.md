# V2 无壁 TGV 配对复核与壳能谱

2026-12-16，当前支线三阶构建。**物理验收仍待定**。128³ Smagorinsky 耗散峰偏早，已补[独立 512³ 伪谱对照](V2_FOURIER.md)，[追加 192³](V2_MIDPOINT.md)与 256³ 满足本例标量和总谱判据。保留[64³ 失败记录](FLAT_CONTROL.md)，没有重跑或延长负分布轨迹。曲面 W1 暂缓，Ahmed Body 仍锁定。

## 标量复核

Re=1600，周期立方体边长 2π，U₀=0.04，ν=0.000025，同一网格共用初态。分子黏度对照为 laminar，SGS 为 Smagorinsky，Cs=0.10。按 [T07](../TGV3D/T07_dns_re1600.py) 固定的 [DNS 标量表](https://cfd.ku.edu/hiocfd/spectral_Re1600_512.gdiag) 和原门槛复算。表中前三项为百分数，峰时绝对误差以 DNS 峰时 8.97 为基准。

|网格与模型|动能相对 RMS|耗散归一 RMS|峰高相对误差|峰时|峰时误差|质量漂移|
|---|---:|---:|---:|---:|---:|---:|
|门槛|≤5|≤10|≤10|—|≤0.5|≤1e-8|
|128³ 分子|0.492|2.033|3.782|8.78664|0.18336|4.80e-11|
|128³ SGS|1.866|5.042|6.440|8.44303|**0.52697**|1.01e-10|
|256³ 分子|0.246|1.221|2.336|8.93390|0.03610|2.07e-11|
|256³ SGS|0.558|1.138|0.525|8.88482|0.08518|2.36e-11|

[128³](v2_20261216/tgv128.json) 和 [256³](v2_20261216/tgv256.json) 的步数分别为 5093 和 10186。前处理输入由同一 128³ 模板替换网格数，256³ 模板中的旧步数与间隔不控制独立求解器。实际指定 max_step=100000，stop_time=250。逐日志核对首步、每 25／50 步及末步，各 205 次。采样最小分布 ≥0.0160，未见非有限值，未逐步验证全域 Ma。与[历史构建](control_20261215/decay.json)逐项比较，共有标量字段除日志哈希外一致。此处只判本次记录。

## 网格敏感性

按物理方向输出的速度除以 U₀，逐分量减体平均。各分量 FFT 除以 N³，单边谱除零频和偶数网格 Nyquist 面外加倍。每壳累加三分量模方之和的一半，壳号 floor(|k|+0.5)。不按密度加权。初态第 2 壳与 1/8 的绝对差小于 3e-12，16 帧全谱与实空间涨落动能的最大相对差为 3.96e-15 以内。

[共同壳对比](v2_20261216/grid.json)取完整壳 1～63，排除 128³ Nyquist 面，不平滑。相对差为逐壳能量绝对差之和除以 256³ 同范围能量之和。两网格取实际最近输出时刻，未作时间插值。此处只衡量网格敏感性，不应用独立 DNS 谱建议门槛。

|128³ t*|256³ t*|分子相对差|SGS 相对差|SGS 壳 33～63 能量比（128³ / 256³）|
|---:|---:|---:|---:|---:|
|4.99710|5.00200|0.431%|0.667%|65.2%|
|8.99477|9.00361|5.675%|6.763%|51.7%|
|10.00008|10.00008|6.404%|6.428%|47.6%|

末时刻 SGS 高频段差异明显。总谱相对差受低波数能量主导，不能据此排除欠分辨率影响，也不能由三个时刻确定峰时提前的原因。保持原参数与采样判据。

## 复现和资源

本地工作站单 rank、GPU 2，UUID 为 GPU-f6dcde85-cf4e-59ff-5179-bc9622219051。两个构建均为 FP32 偏差存储、测试钩子关闭。AMReX 26.11 在 lbm3d-cpu-eb-20261212/eb-prod-jqdg_51c/hf 下，前处理使用 unified/amcpu，求解使用 deps/amrex。二进制、输入和参考哈希见各网格 JSON。按本次目录布局，从工作站源码根目录执行，输出目录须尚不存在。

```bash
export CUDA_VISIBLE_DEVICES=2 LBM_GPU_MAP=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
d=Benchmarks/TGV3D
for n in 128 256; do
    python3 "$d/tgv_spectrum.py" ../cpu/lbm3d_preprocess_contract ../prod/lbm3d_solver_contract \
        ~/workspace/LBM/deps/lbm3d-spectral-Re1600-512.gdiag "../v2_$n" --grid "$n" --gpu 2 --scratch /dev/shm
done
# 直接使用归档复核，无需 GPU
python3 "$d/tgv_spectrum_compare.py" Benchmarks/ChannelWMLES/v2_20261216
python3 -m unittest discover -s "$d" -p test_tgv_spectrum.py
```

四次求解进程分别用时 9.71、10.10、90.31、88.22 秒，合计约 0.055 卡时，含初始化与科学场 I/O，未计 CPU 前处理及离线 FFT。共享环境，不能作性能验收。主 Arena 使用量记录为 204／1373 MB，未测整卡峰值。单次临时 HDF5 约 0.85／6.27 GB，复用现有等步长输出，按模型逐个读完删除。FFT 在单机内存处理，仅适用本次小规模研究，未验证分布式 FFT。

## 128³ 峰时相位复核（2026-12-16）

[逐步标量结果](v2_20261216/phase.json)使用上文相同构建和输入。GPU 0 单卡 11.33 秒，主 Arena 204 MB，不输出体数据。5093 个求解步中最小分布 0.021319，全部 205 个原时刻的 T07 标量逐项一致。固定两侧各 25 步的差分跨度，枚举 25 种采样相位。峰时为 8.44303～8.49015，其中 14 种超过原门槛。另一套保留首末短间隔的旧归约给出相同的 25 个峰值与时刻。各相位来自同一轨迹，不作概率解释。

允许任意整步作中心，半跨度分别为 1、5、25 步时，峰时为 8.44107、8.44107、8.46463。相对 DNS 8.97 的绝对差均大于 0.5。峰时对采样相位敏感，增加采样密度没有消除峰值提前。**原判据下 128³ Smagorinsky 仍失败**。

复现时以原模板制作同一初态，单独运行 Smagorinsky，设置 `lbm3d.metrics_interval=1`，去掉科学场输出，保留其余求解参数。下列归约依赖本次原日志哈希和固定 DNS 表。

```sh
python3 Benchmarks/TGV3D/tgv_peak_phase.py ../v2_phase/dense.log ../v2_128/smagorinsky.log ~/workspace/LBM/deps/lbm3d-spectral-Re1600-512.gdiag
```

## 独立谱数据筛选

复核 PHiLiP 后处理仓库同一提交下标为 t*=9 的 [Carton de Wiart 数据](https://github.com/jbrillon/PHiLiP-Post-Processing/blob/ca2c768e50fbff1aa8de587e7ff66c6fccd44663/cases/taylor_green_vortex/data/carton2014_spectral_512_spectra_t9.txt)与 [van Rees 数据](https://github.com/jbrillon/PHiLiP-Post-Processing/blob/ca2c768e50fbff1aa8de587e7ff66c6fccd44663/cases/taylor_green_vortex/data/van_rees_dns_spectra_t9.txt)。两表仅列 x、y。前者最初两个横坐标约 3.985 和 4.031，按本项目规则同落第 4 壳。后者从 2 跳到约 9.884。无法据此恢复完整的 1～63 壳能量和归一化，未做插值补壳或套用 15% 建议门槛。另按相同分壳定义[本地计算了独立参考](V2_FOURIER.md)。
