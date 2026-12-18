# W2.2 无壁版本一致性复核

2026-12-17，本地工作站 GPU 0、1，单轨迹单卡，同档两模型并发，三档依次运行。共 45,838 个时间步，未增加通道流计算。使用同一已核验的前处理程序和原始输入，切换至 W2.1 C 求解器。[程序哈希](binaries.sha256)中依次为 C、原前处理及原求解器。

|网格|每组步数|SGS 峰时绝对误差|SGS 最大壳谱 L1|结论|
|---|---:|---:|---:|---|
|128³|5093|0.526970|8.455%|峰时超过 0.5，保留分辨率限制|
|192³|7640|0.106782|6.153%|达标|
|256³|10186|0.085183|4.643%|达标|

[原安装版](../../V2_RELEASE_SPECTRUM.md)和本次运行的 laminar 及 Smagorinsky 全部逐步 LBM_METRICS 记录逐字节相同。每条轨迹在 0、5、9、10 四个时刻的均值与壳谱全部相同。核验原始日志与壳谱文件摘要、DNS 表及伪谱参考、相位敏感性、质量和安全诊断。详见[直接对照](comparison.json)与[本次判据](results.json)。关闭上述 V2 版本适用性缺口。范围不含未测路径、全场逐位证明或安装介质签名。64³ 历史失败不变。

原审核器要求日志自带 manifest_sha256，C 安装目录无该记录，首次审核拒收。在独立目录对审核器应用 [identity.patch](identity.patch)，核对日志程序绝对路径、实际程序 SHA256 和已冻结的 C 哈希，保留前处理清单和全部数值判据。原始日志、求解器与仓库审核器均未更改。

复算沿用 [V2 方法](../../TESTS.md#新版安装包逐步标量和能谱)。在工作站运行根目录设置 root 为当前绝对路径，加载 ./env，PYTHONPATH 前置 w21c/src/Benchmarks/TGV3D，OPENBLAS_NUM_THREADS=1。w22v/bin 两链接指向 w21c/install/bin/exaflow 和 physicslog/unpack/exaflow/bin/exaflow_preprocess。在空的输出网格目录创建前运行以下生成命令，复核已生成数据时跳过生成。

~~~sh
python3 - <<'PY'
from pathlib import Path
import tgv_release_spectrum as t
for n in (192, 256, 128):
    t.generate(Path("w22v").resolve(), Path("candidatecheck")/str(n),
               Path("w22v")/str(n), n, Path("/dev/shm"), True)
PY
cd w22v
bash verify.sh > results.json
python3 compare.py
~~~

临时科学场由生成器回收，保留紧凑统计、复核脚本和工作站原始标量证据。
