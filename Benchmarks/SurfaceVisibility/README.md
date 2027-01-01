# 表面支撑可见性搜索研究

VS3 离线诊断、VS4.3 非空格位图原型和日志汇总器只在历史版本中保留。以下命令均在匹配版本中使用。研究基线为 `9c5f43d6`，其源码树与 `db8e0d4c` 相同。

## 生成独立副本

复现时请在包含生成器和匹配源码的[历史版本 `21ed957d`](https://github.com/EITAeroacoustics/LBM3D/tree/21ed957d749b89aa0abeb7954e0441b88977145b/Benchmarks/SurfaceVisibility)根目录执行。当前主线的 `SurfaceSupport.cpp` 已变化，生成器会拒绝其摘要。迁移前须重新审查替换位置和数值语义，保留 SHA-256 校验。输出子目录须位于工作树外且尚未创建。

```sh
work=$(mktemp -d)
for variant in base profile list
do
    python3 -B Benchmarks/SurfaceVisibility/generate.py "$variant" "$work/$variant"
done
```

| 入口 | 文件 | 用途 |
| --- | --- | --- |
| `base` | SurfaceSupport.cpp | VS3 原始对照 |
| `profile` | SurfaceSupport.cpp、preprocess.cpp | VS4.0 统计障碍交换、建表、拟合、可见性搜索及写表耗时 |
| `list` | SurfaceSupport.cpp | VS4.3 仅在原生表预计算时按面元压缩非空格 |

在独立 CPU 构建目录沿用原前处理的编译参数和依赖，保留 C++20、双精度 AMReX、MPI/OpenMP 和原浮点语义。使用原文件所在目录作为头文件搜索路径。每个入口单独链接，仅替换同名目标文件。整包对照使用无插桩的 `base` 和 `list`，固定输入、绑核、进程和线程数，交错运行并回读逻辑包。

## 读取 VS4.0 诊断

将同一次 MPI 调用各秩的标准错误分别保存为 `rank-0.err` 等文件，在日志目录为 `logs` 的四进程 D48 试验中运行以下命令。

```sh
python3 -B Benchmarks/SurfaceVisibility/summary_vs.py --ranks 4 --d 48 logs/rank-*.err
```

`--d 48` 和 `--d 96` 用于核对对应的四进程历史工作量。其他几何省略该参数，并指定实际进程数。每个秩的日志只传一次。汇总器读取 `VS4` 行，核对秩、调用序号和计数关系，输出 JSON。写表及等待时间另见 `VSWRITE` 行的 `seconds` 字段。嵌套计时不可相加，短事件抽样只用于定位开销。

## VS4.3 的适用边界

每次拟合和重试都在栈上重建当前候选盒的位图，每个 z 层使用一个 64 位字，每个 y 行占一字节。保留缺失格、实心格及无三角形障碍，按 x 最快的原顺序访问。任一轴宽度超过 7、质心格不在候选盒内或超出当前块的扩展范围时，走 VS3 原遍历。

四种几何的同程序交错建表累计耗时下降约 7.7%～8.3%。D96 六对独立程序的整包耗时配对变化中位数为 +0.01%，一次异常慢样本未复现。尚无稳定整包收益，位图仅供研究。后续试验仍须逐射线核对可见性和首个遮挡，并逐位比较支撑表行起点、偏移类型、偏移和权重。

全部试验记录、原始候选补丁、撤回方案及复测结果保留在独立归档 `ExaFlow-VS45-db8e0d4c`。其中 `proof.sha` 记录 817 份证据，`report.sha` 记录报告及研究补丁的校验值。归档未纳入源码树。
