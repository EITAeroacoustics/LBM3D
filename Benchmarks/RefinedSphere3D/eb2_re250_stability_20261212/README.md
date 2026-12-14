# Re=250 球体的载荷振荡与网格复核

**x 入口、出口各设 12 个 L0 格的 Type II 缓冲，保留 y/z 周期后，D48 和 D96 都没有重现后期增长。** 无缓冲 D48 的阻力标准差从 0.01624 增到 0.07191，双端缓冲后从 0.000358 降到 0.000115。D48 上已能扭转增长，D96 的作用主要体现在平均载荷。没有调整 EB2 容差、D3Q19 反射映射、碰撞格式、初始扰动或物理放行阈值。

![逐窗载荷标准差](loads.png)

## 同一物理窗口的结果

按[验收协议](../ACCEPTANCE.md)将后期窗口固定在 t*=150–200。参考量取 [Kim、Kim 和 Choi（2001）第 148 页表 II](https://electronicsandbooks.com/edt/manual/Magazine/J/Journal%20of%20Computational%20Physics/Volume%20171/1/6.pdf#page=17) 的 C_D=0.701、C_L=0.059。同页另列笛卡尔坐标下的 0.706、0.061，未改用这组数值计算误差。

| 双端缓冲 | 平均 C_D | 相对参考偏差 | C_L | 相对参考偏差 | 最后 25 单位 σ(C_D) | 最后 25 单位 σ(C_Ly) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [D48](d48/result.json) | 0.727791 | 3.82% | 0.061879 | 4.88% | 0.000115 | 0.000075 |
| [D96](d96/result.json) | 0.726007 | 3.57% | 0.059759 | 1.29% | 0.000112 | 0.000072 |

D48 到 D96，按 D48 均值归一，阻力变化 -0.245%，升力变化 -3.426%。两次长算分别用 1 和 4 张卡。两档均通过 T40 原有五项检查且未触发新增波动预警。原[无缓冲记录](unbuffered_gates.json)仍触发预警。

| 区间 | D48 σ(C_D) | D96 σ(C_D) | D48 σ(C_Ly) | D96 σ(C_Ly) |
| --- | ---: | ---: | ---: | ---: |
| [100, 125) | 0.0003582 | 0.0003464 | 0.0002550 | 0.0002462 |
| [125, 150) | 0.0001991 | 0.0001927 | 0.0001528 | 0.0001472 |
| [150, 175) | 0.0001608 | 0.0001557 | 0.0001043 | 0.0001006 |
| [175, 200) | 0.0001154 | 0.0001119 | 0.0000749 | 0.0000723 |

- [D48 近壁采样](d48/near.json)检查 3,936 个迎风区切格。α≥0.01 的逆向流体体积占比为 0.0000%，α<0.01 的 392 格最小 ρ=0.990624，最小切向速度为 0.024538 U∞。见[逐窗检查](d48/gates.json)和[逐步载荷](d48/loads.csv.gz)。
- [D96 近壁采样](d96/near.json)检查 15,768 个迎风区切格。α≥0.01 的逆向流体体积占比为 0.0000%，α<0.01 的 1720 格最小 ρ=0.991031，最小切向速度为 0.012505 U∞。见[逐窗检查](d96/gates.json)和[逐步载荷](d96/loads.csv.gz)。

**放行限制**　弱周期成分仍可测到，有限窗内标准差衰减不能证明任意更长时间都稳定。两档近壁细化不满足三档网格收敛要求，尚需球面、界面和域边界敏感性检查，以及缓冲源项在内的完整收支核对。Re=250 整体验收未完成，Re=100／300 继续暂停。

## D48 的定位试验

固定球心 (96, 96, 96)、D=12、来流速度 0.1、ν=0.0048、尾流扰动 0.01。域为 384×192×192，L0 为 192×96×96，格宽 2，最大网格块边长 32，阻塞因子 2。二进制 STL 五次细分，V18 的 EB2 子格数为每轴 4。L0 时间步长 2，Δt*=1/60。从同一初态开始，每个粗步按原有球体载荷符号记录一次，使用 ρ₀=1 和迎风面积 πD²/4 归一。C_L 取横向载荷均值向量的模。没有平滑、重采样或扣除振荡项。

[初始扰动](../../Sphere3D/PreprocessCase.cpp#L98)是局部横向速度扰动，中心 (114,96,96)，距球心下游 1.5D，宽度 D。幅值 0.01 为 0.1U∞，只在初态施加，入口和推进中均无持续激励。直接读取 D96 包的 L1 有效区，格心 (114.5,96.5,96.5) 的 (ρ,uₓ,uᵧ,u_z) 为 (1,0.1,0.00995667625,0.00001731596)。在 x=114.5、y=99.5，z=99.5 和 92.5 的 u_z 分别为 ±0.0007806411。三个点四分量与解析初场的最大绝对差 2.17×10⁻¹⁹。D48 到 D96 固定了扰动函数；新增细格改变离散采样。

四组采用同一求解器，各用单卡跑满 12,000 步。每组 2,086 个几何和输运分片逐字节一致，初态文件也逐字节一致。[对照数据](comparison.json)记录各包 Header 哈希、输入哈希、逐窗统计、频谱和探针摘要。分片和初态摘要分别在包内对 `EB2` 与 `Level*` 下按 C 区域排序的全部文件、`InitialMacros*` 文件生成 `sha256sum` 清单，再对清单求 SHA-256。无缓冲单卡与[原四卡历史](../eb2_re250_d48_20261212/t200/result.json)逐步对齐，三个载荷系数最大绝对差 2.45×10⁻¹³ 以内。

表中均值使用含两端点的 150–200 窗，共 3,001 点。波动统计用相邻的左闭右开区间，末段为 [175, 200)，共 1,500 点。ρ 的最大标准差取 43 个固定探针各自的时域标准差最大值。

| 边界配置 | 平均 C_D | C_L | 末段 σ(C_D) | 末段 σ(C_Ly) | 末段最大 σ(ρ) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 无缓冲，周期侧面 | 0.727396 | 0.061895 | 0.071907 | 0.032946 | 1.41×10⁻² |
| 仅入口 12 格，周期侧面 | 0.727691 | 0.061855 | 0.000194 | 0.000120 | 1.76×10⁻⁵ |
| 双端各 12 格，周期侧面 | 0.727791 | 0.061879 | 0.000115 | 0.000075 | 1.15×10⁻⁵ |
| 六面各 12 格，侧面开放远场 | 0.728250 | 0.061866 | 1.01×10⁻⁷ | 8.96×10⁻⁸ | 5.02×10⁻⁹ |

仅入口即能扭转增幅，补上出口进一步减弱残余波动。六面组同时改变侧面物理条件和吸收区域，不能将额外的衰减单独归因于某一种设置。保留周期侧面便于按现行协议做网格和侧距试验。双端各 12 个 L0 格对应各 2D，最大强度 0.15，沿法向二次变化，在 L0 共覆盖 221,184 格，占 12.5%。求解器和前处理没有新增全局默认厚度。

### 扰动传播

对[探针](watch.csv)每 4 粗步记录的密度，取两组的绝对差首次超过 10⁻⁶ 的时刻。沿轴线，入口对照取 x=31 至球前的 10 点，出口对照取 x=359 至球后的 17 点。使用实际格心而非请求坐标，以 x 对物理时间作线性拟合。

- 无缓冲与仅入口的差异从上游向球体传播，拟合速度 +0.648，顺流声速 U∞+1/√3 约 +0.677。第 122 步出现 |ΔC_D|>10⁻⁴。
- 仅入口与双端的差异从下游向球体传播，拟合速度 −0.469，逆流声速 U∞−1/√3 约 −0.477。第 479 步出现 |ΔC_D|>10⁻⁴。
- 对 [175, 200) 序列去均值、作离散傅里叶变换，频率间隔为 0.04。无缓冲时阻力、横向升力与球前探针 11 的密度主峰同在 St=2.08。双端缓冲后，阻力最大非零频点由 2.08 转到 0.80，幅值从 0.04985 降至 0.0000858，球前密度主峰也移至 0.80。

双端缓冲的 D96 在四个窗口内，St=2.08 的阻力幅值由 5.85×10⁻⁵ 降至 6.34×10⁻⁶。两档网格的末段 C_Ly 主峰都在 St=1.28。D96 这一频点四段幅值分别为 1.37×10⁻⁴、3.61×10⁻⁵、4.04×10⁻⁵、5.27×10⁻⁵。后两段该频点有回升，逐段下降的是总标准差和每段最大谱峰。单频幅值按 2|FFT|/N 归一。

以上结果支持开边界声波反馈参与放大。传播时间由采样间隔和差值阈值估计，不能给出精确反射率。未独立移动加密界面，无法排除层间反射参与反馈。

## 网格与并行检查

D96 以相同四层基网格为起点。先用 T38 生成覆盖较宽的五层源包，再按源包实际 EB2 支撑生成目标壳层。旧脚本未写出自身支撑检查要求的入口、出口厚度，且用目标基网格的块数去检查源包。现已显式写入固定案例的两面厚度，并按源包自己的五层布局检查记录。[生成清单](d96/manifest.json)和 [T39 审查](d96/support.json)分别保留目标和源包证据。L0–L2 不变，L3 为父层保护增加 768 格。L4 格宽 0.125，637 块共 389,632 格，保留源包的 43,256 个切格和 82,600 个保护中心，L0–L3 有效切格均为零。相同 STL 便于分辨网格影响，不能代替球面剖分敏感性试验。

- 工作站为 Tesla V100-SXM2-32GB。源码校验和同步。AMReX 26.11 分用 `amrex-26.11-cpu-omp-eb-install-20261212` 和 `amrex-26.11-install-3d-mpi-cuda`。FP32 偏差存储，FP64 运算，生产构建关闭测试钩子，T34 契约构建开启。
- [T33](d48/t33.json) 在 4 rank 写包，1／2／4 rank 回读宏观初态和反射计划。D96 前处理各 rank 的最细层块数为 194、186、111、146，反射路径数为 610136、594538、617728、586190，路径数最大值为平均值的 1.026 倍。这只描述写包分工。求解器运行时重新分区，本次不推断推进速度或扩展效率。
- [无缓冲 D48](unbuffered_t34.json)、[双端 D48](d48/t34.json)、[双端 D96](d96/t34.json) 的 T34 均通过 0／1／2／10 粗步 × 1／2／4 rank 全层有效区 19 分量逐位检查。T61 的开放、镜面对称和重叠稀疏缓冲小球也各通过 12 组。无缓冲周期侧面的质量动量账本可用；启用缓冲后，单用 x 面通量无法解释吸收项，T34 标明账本不可用。
- D48 长算启动时 T35 还没有 `case.sponge_faces` 字段。保留原始 JSON 与哈希，四份完整日志均已用更新后的 T35 复核，包内厚度、强度、运行时覆盖格数和原始摘要均匹配。D48 的 T33 和带探针长算分别写包，两者 Header、静态分片和初态一致。


## 复现

在工程根目录设置 `CPU`、`GPU`、`CHECK` 分别指向前处理、生产求解器和测试钩子构建目录。`out` 取共享文件系统的新目录。前处理使用 4 个 MPI rank。下面的命令复现双端缓冲案例，D48 逐时探针仅在定位时添加。

```sh
set -e
bench="$PWD/Benchmarks/RefinedSphere3D"
out="$PWD/runs/sphere-stability"
base="$bench/sphere_shell_r5_8_layout.txt"
mkdir -p "$out"
export OMP_NUM_THREADS=3
python3 "$bench/T33_sparse_sphere.py" "$CPU/lbm3d_preprocess" "$GPU/lbm3d" "$out/d48" \
  --x-sponge-cells 12 12 --ranks 4 --gpu-devices 0,1,2,3 \
  --package-contract "$CHECK/lbm3d_refinement_package_contract" \
  --transport-package-contract "$CHECK/lbm3d_reflected_transport_distributed_contract"

export OMP_NUM_THREADS=4
python3 "$bench/T38_l4_surface_shell.py" "$out/source96" --base-layout "$base"
mpirun --bind-to none -np 4 "$CPU/lbm3d_preprocess" "$out/source96/inputs"
python3 "$bench/T38_l4_surface_shell.py" "$out/d96" --base-layout "$base" \
  --support-package "$out/source96/package" --block-edge 4
mpirun --bind-to none -np 4 "$CPU/lbm3d_preprocess" "$out/d96/inputs"
python3 "$bench/T39_l4_package_support.py" "$out/d96/package" \
  "$out/d96/refinement_layout.txt" "$out/d96/support.json" \
  --source-snapshot "$out/source96/package" --block-edge 4

export OMP_NUM_THREADS=3
for mesh in d48 d96; do
  d="$out/$mesh"
  width=0.25
  ranks=1
  layout="$base"
  if [ "$mesh" = d96 ]; then
    width=0.125
    ranks=4
    layout="$d/refinement_layout.txt"
  fi
  python3 "$bench/T34_sparse_sphere_bits.py" "$CHECK/lbm3d_refined_surfel_contract" \
    "$d/inputs" "$d/bitwise" --reviewed-layout "$layout"
  python3 "$bench/T36_near_wall.py" prepare "$d/package" "$d/points.csv" "$d/meta.json" \
    --cell-width "$width"
  python3 "$bench/T35_re250_sparse.py" "$GPU/lbm3d" "$d/inputs" "$d/long" \
    --steps 12000 --ranks "$ranks" --load-interval 1 --metrics-interval 60 \
    --window-start-tstar 150 --window-end-tstar 200 --sample-points-input "$d/points.csv"
  python3 "$bench/T36_near_wall.py" analyze "$d/meta.json" "$d/long/result.json" \
    "$d/long/sample_points_output.csv" "$d/long/near.json"
  python3 "$bench/T40_re250_fixed_gates.py" "$d/long/result.json" "$d/long/near.json" \
    "$d/long/gates.json" --check-loads "$d/long/loads.csv"
done
```

复现空间诊断时，在 D48 的 T35 运行前向各自的 `inputs` 追加以下配置，输入和输出使用绝对路径。每 4 粗步采样一次。定位组使用同一二进制 STL，分别重新前处理。无缓冲省略两端厚度，仅入口用 `--x-sponge-cells 12 0`。六面组另设 `geometry.is_periodic = 0 0 0`、`sphere.side_far_field = 1`，向 y、z 的 min、max 四面逐一写入 12 格厚度，再调用前处理程序。

```text
lbm3d.probe_groups = wall
lbm3d.probe.wall.input = /absolute/path/to/watch.csv
lbm3d.probe.wall.output = /absolute/output/probes.csv
lbm3d.probe.wall.fields = rho ux uy uz
lbm3d.probe.wall.interval_steps = 4
```

载荷检查也可直接使用本页归档。T40 先核对未压缩 CSV 的 SHA-256、逐步编号、时间和有限性。去掉 `--check-loads` 仍可复查历史五项标量。带此参数时，若最后两段任一段的 σ(C_D)/均值超过 0.005，或两个横向分量的标准差平方和开方超过 0.002，则另报 `load_fluctuation_alert` 并返回非零。这里借用半窗均值漂移的量级作为工程预警，不改[冻结协议](../ACCEPTANCE.md)。未触发预警也需检查持续周期性。T49 遇到带波动检查的 T40 报告，会从 T35 结果同目录的 `loads.csv` 或 `loads.csv.gz` 重算，波动预警会阻止稳态放行。

```sh
for mesh in d48 d96; do
  d="$bench/eb2_re250_stability_20261212/$mesh"
  python3 "$bench/T40_re250_fixed_gates.py" "$d/result.json" "$d/near.json" \
    "$out/$mesh-recheck.json" --check-loads "$d/loads.csv.gz"
done
```
