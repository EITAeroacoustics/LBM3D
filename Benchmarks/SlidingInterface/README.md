# 滑移界面研究与验收

**Pgram-3D（三维交体守恒滑移界面）** 是当前唯一继续开发的体积重映射方案，历史代号为 F。封口圆柱采用自适应同心环、S2 散射、全方向三维交体与五矩配平。仍限单进程研究，未更改生产入口、案例包或断点协议。详见 [Pgram 算法和历轮验证](PGRAM.md)。

## 实现范围

- [几何与交体](../../Tests/SlidingInterface/PgramAll.H)利用回转对称性复用几何，按局部格距布置端面同心环，正反向共用交体关系。
- [Pgram-3D 推进](../../Tests/SlidingInterface/Pgram3D.H)在 S2 碰撞后投影接收量，随后与[基础推进](../../Source/SlidingInterface/PgramFlow.H)共用五矩配平和回读检查。守恒量为质量、三分量动量和轴向角动量。
- 当前验证程序通过显式构建目标启用。分域与续算试验覆盖基础交换，Pgram-3D 暂限单进程封口圆柱。

## 当前复核入口

在工作站新建空目录，指定 CPU 与 CUDA 构建目录、单张已分配 GPU 和六面缓冲的 D24 V25 案例包（切格每轴细分 2）。以下为 Bash 短算。剪切和张量取 R12，旋转球取 640 步，均不替代三档收敛和长期稳定性验证。

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
"$CPU/lbm3d_pgram_revolution" pg.all_check=1 pg.ring_sampling=1 >geometry.log
export CUDA_VISIBLE_DEVICES="${CARD:?}"
f=(amrex.the_arena_init_size=134217728 pg.shape=2 pg.incident=1
   pg.tau=.500144 pg.cs=.16 pg.remap_volume=3 pg.ring_sampling=1)
flow=("$GPU/lbm3d_pgram_flow" "${f[@]}" pg.bgk=1 pg.phase=1 pg.scale=1)
"${flow[@]}" >shear.log
"${flow[@]}" pg.tensor=1 pg.initial=1.731 >tensor.log
"$GPU/lbm3d_pgram_eb_flow" "${f[@]}" pg.package="$PACKAGE" pg.open=1 \
  pg.ports=1 pg.paired=1 pg.spin=.001 pg.steps=640 >ball.log
```

两项重映射参数须同时指定。核对 `PG_RINGS`、`PG_STUDY all_volume`、`PG_REMAP` 及各算例终止记录。剪切和张量由 `pgram.measure` 以 `remap=3` 判读，旋转球用 `pgram_open._read("C2", path, remap=3, short_load=True)`。不选重映射的单域、基础 Pgram 及分域续算等独立验证仍保留，不能计作 Pgram-3D 验收。

## 已退役方案

- 原 SI01～SI06 完整格切链、20/40 点重构、极坐标和梯度插值、环滤波的独立 GPU 程序及启动脚本已退役。保留共享算子、独立参考、历史判读和[原始验证结论](RESULTS.md)。
- 分片重映射、简化柱面 S、同环简化 SR 和等点数环 U 已退出推进。旧参数会报错。保留读取这些记录的校验器，避免改变历史比较结论。CPU 独立几何对照仍可检查等点数环。
- 退役前工作树完整源码位于工作站 `/home/hanbo/workspace/LBM/runs/siretainF-167527fb.DMnkoT1W/archive/original.tar.zst`。需要复现旧方法时，在独立空目录解包，使用同目录 `original.sha256` 从解包根目录校验，按快照内的 README 运行。旧包与历轮记录均保留。

## 历史 SI01～SI06 记录

<details>
<summary>以下操作、文件和“默认”均指退役前的工作树，仅供复现旧结果。</summary>

本目录给出 SI01～SI06 的研究入口。各档实测、失稳复现和方案取舍见[验证记录](RESULTS.md)。生产输入、默认求解器、固定网格案例包及断点协议未增加滑移配置。实验程序通过独立的 CMake 目标构建。物理签收仍由用户决定。

新增的 [Pgram 体积守恒试验](PGRAM.md) 单独说明 PG01～PG09 的建表、碰撞、逐对收支、复现和限制。下文完整格切链、单侧重构及偏移 FP32 存储的说明适用于原 SI 对照。Pgram 曲面研究驱动单独使用 FP64 切格体积及惯性系宏观量。

## 适用范围

- 两套真实的单层 `LBM3D`，同格距、同时间步。分别保留完整的 AA 存储，只从所属区域取物理状态。由 `MultiRegionDriver` 先读取双方旧态，再推进。支持周期圆柱、球面、封口圆柱、带端面的圆台、扁椭球面和单端封闭圆锥。动态验证围绕过域中心的 x 轴匀速旋转。
- 格距和时间步均取 1。原对照保持 τ = 1、ν = 1/6，碰撞后只需平衡态和 Guo 源项。球形界面的[可变松弛时间试验](#可变松弛时间与非平衡应力)另传六分量应力。旋转区用隐式半步恢复相对速度，加科氏和离心项。验证驱动重写转动域碰撞后的存储槽，仍支付固定域碰撞开销。[双域续算](#双域换秩续算)限于完整周期域的分片试验。尚未验证变速、跨层交界面、运动壁面律或生产联合断点。
- [解析几何](revolution.py)允许任意正交右手轴系和分段母线，独立参考按角格断点分段积分。它也覆盖双侧角格数不同的情况。GPU 原型限于上述同轴几何，切链两侧为完整流体格，单位迁移体积。EB2 切格和重构支撑必须位于内域。
- `Interface.H`在初始化时复用等截面和轴向重复的环表。每步重新读取有效格，拟合单侧多项式（历史快照中的 Ring.H），默认支撑为 40 点三次，压缩方案为 20 点二次，候选格不足时扩大同侧搜索窗，再按距离加权并用两遍正交化做 QR。每次都在同一个虚拟上游位置评价。独立纯环的四点 Lagrange 误差与完整空间预测分列。
- [五分量收支](../../Source/SlidingInterface/Transfer.H)按下一步惯性坐标统计质量、三个方向的动量和绕轴角动量。先按权重补缺失通道的质量，计入随之带来的冲量，再对切链接收带的 19 个方向施加零质量冲量和轴矩修正。只适用于横截面对称、接收格横向质心为零的布局。没有全域改密度或截断负分布。
- `Rotating.cpp`独立核算接收带相对普通迁移的变化。`SI_RAW` 和 `SI_STORED` 的五个分量均先除以当步交换质量，再分别取全程绝对值峰值。`SI_CUMULATIVE` 的前五项是结束时各分量有符号残差之和除以累计交换质量。三组输出中的轴矩均另除以界面特征半径。最后一项给出误差占 FP32 偏移存储舍入估计的最大比例。这项检查不涵盖全场体源和 EB 载荷联合平衡。

步内交弧先从内侧对解析面二分求出共同交点，正反切链共享角格数和角度。将交点分给相邻两节点，再与整步内两至三个扇区的重叠份额合成，得到至多四个非负权重。若步内越过角格边缘则分段积分。对每个供体分别在旧时刻虚拟上游点评价多项式，转到接收参考系计算碰后分布，最后按份额组合。该实现精确积分的是几何重叠，流场仍使用同一时刻的预测。没有逐子弧配对状态或局部守恒证明。

默认使用步内交弧。`si.arcs=0` 比较四节点 B 样条混合。`si.cubic=0` 关闭交弧，比较两节点线性混合，两者都沿用同一套 40 点单侧三次拟合。`si.direct=1` 只用于零转速同构直通对照。

## 复现步骤

使用授权 Linux 工作站和项目已有的 CPU、GPU、TEST 三个 Ninja 构建目录。CPU 配置支持前处理，GPU 配置关闭测试钩子，TEST 配置开启 `LBM_ENABLE_TEST_HOOKS`。两套 GPU 配置均以双精度计算，FP32 存储静止平衡态偏差。两个测试目标都从默认构建中排除。

以下命令从源码树根目录运行。先指定绝对路径 `CPU`、`GPU`、`TEST`、本批全新输出目录 `OUT` 和两张空闲卡的物理编号 `FIRST_GPU`、`SECOND_GPU`。构建按配置串行，回归目录禁止复用。

```sh
set -eu
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir "$OUT"
python3 -B -m unittest Benchmarks/SlidingInterface/test_*.py
python3 -B Tools/incremental_build.py "$CPU" lbm3d_preprocess_contract lbm3d_eb_package_contract -j 4
python3 -B Tools/incremental_build.py "$GPU" lbm3d_si_aligned lbm3d_si_rotating -j 4
python3 -B Tools/incremental_build.py "$TEST" lbm3d_si_rotating -j 4
python3 -B -m Benchmarks.SlidingInterface.sphere_fixture --build "$CPU" --output "$OUT/D24"
export CUDA_VISIBLE_DEVICES="$FIRST_GPU" OMP_NUM_THREADS=1
python3 -B -m Benchmarks.SlidingInterface.run --build "$TEST" --output "$OUT/series" \
    --eb "$OUT/D24/sphere" > "$OUT/series.json"
python3 -B -m Benchmarks.SlidingInterface.tail --build "$GPU" --output "$OUT/tail"
for entry in rest10:1 uniform10:2; do
    folder="$OUT/drift/${entry%:*}"
    mkdir -p "$folder"
    (cd "$folder" && "$GPU/lbm3d_si_rotating" amrex.the_arena_init_size=134217728 \
        si.case="${entry#*:}" si.steps=62832 > run.log 2>&1)
done
python3 -B -m Benchmarks.SlidingInterface.stability "$OUT/drift" > "$OUT/drift.json"
for entry in rest1:1 uniform1:2; do
    folder="$OUT/slow/${entry%:*}"
    mkdir -p "$folder"
    (cd "$folder" && "$GPU/lbm3d_si_rotating" amrex.the_arena_init_size=134217728 \
        si.case="${entry#*:}" si.radius=54 si.spin=0.00011111111111111112 \
        si.steps=56556 > run.log 2>&1)
done
python3 -B -m Benchmarks.SlidingInterface.stability "$OUT/slow" --slow > "$OUT/slow.json"
export CUDA_VISIBLE_DEVICES="$FIRST_GPU,$SECOND_GPU"
python3 -B -m Benchmarks.SlidingInterface.parallel --build "$GPU" --output "$OUT/parallel"
```

R54 慢转复现了 R32 十圈未能检出的不稳定性。两档都要检查途中记录。声学宽域试验另可用 `tail --amplitude 0.0005` 和 `tail --amplitude 0.00025` 在新目录复核幅值敏感性。

只跑不含 EB 的快速对照时，`run` 可用 GPU 构建并省略 `--eb`。它不抵扣三维 EB2 试验。双卡脚本以单卡和双卡顺序执行，检查 PCI 地址和物理核互异，正常结束后保留逐平面摘要及运行日志。按选测器单独执行 `si-dynamic` 时，可将上文 `tail` 命令的 GPU 构建替换为 TEST 构建，并用 D24 包运行一次 `refinement --scale 1`。失败保留日志和待查样本。按[回归收尾要求](../../Tools/regression_selection.md#回归收尾清理)完成归档、回读和本批临时制品清理。

## 怎样判断结果

| 试验 | 主要可观测量 | 必须区分的范围 |
|---|---|---|
| SI01 静水，SI02 惯性均匀流 | 初末速度与密度偏差、十圈内每 512 步及相邻下一步、分区扰动能量、奇偶振荡 | 1e−6 是本研究的长时筛选上限。采样不能证明未记录时刻没有瞬态尖峰 |
| SI03 涡穿越 | 与同分辨率无界面参考比较外侧固定圆盘内的峰值、部分环量、正涡量质心、扰动能量 | 同时保留静止界面、两点和旋转候选，避免把黏性衰减全算到界面上 |
| SI04 声脉冲 | A 的入射和反向特征量、B 的透射、24 步周期相位、独立 D1Q3、两种探针 | 各算例扣自己的无脉冲背景，再扣无界面反向波。44～100、32～130、32～240 分窗报告。端点超过本窗峰值 10% 时，不能认定回波已收完 |
| SI05 同轴圆筒剪切 | 以解析切向速度剖面和力矩为对照，报告内外壁力矩、径向速度和界面邻域误差 | 初态接近稳态，壁面使用半格反弹 |
| SI06 D24 旋转球 | V25 EB2 读回、零转速直通、静水自转、横流正反转、四类界面、各方向正性和力矩 | EB2 球体计算限单卡。半格壁另作单卡、双卡诊断。周期阵列初始横流随时间演化，没有维持入口。未覆盖孤立球、Re=100 和工程物理签收 |

单卡与双卡直通使用八块、两个真实区域，按当前步 AA 相位写入，逐方向比较无界面参考。非零转速按 x 分片，每秩一块，旧态边界平面通过 AMReX `MultiFab::FillBoundary` 交换，按全局平面顺序合并收支。SI02 初态包含轴向变化，避免错发平面被均匀流掩盖。默认比较第 1、2、32、33 步的 19 个物理分布。结果仅验证该布局，未作扩展性能验收。

`SI_COST` 的八列依次为秩号、样本数、完整步秒数、界面拟合与配平秒数、旧态平面交换秒数、接口数组字节、旧态矩数组字节、跨秩矩交换每秩每步发送的有效字节。预热 10 步后取 20 步，包含双域推进和修正写回，省去步后审计。最后三项未计求解器本体、EB、分配器保留空间、Halo 或 MPI 协议开销，不能据此推算生产显存或纯推进速度。

### SI06 同物理时间复核

固定三角化球面、相对域尺寸和界面位置。取 s = 1、2、3。球直径 24s，圆柱界面半径 18s，初始横流 0.04/s，角速度 0.001/s²，步数 512s²。Re_D = 5.76，旋转比 0.3，末相位 0.512 rad。对末 128s² 步逐步旋转到惯性系并平均，横流力以 ½ρU²πD²/4 归一，轴矩取 −Tx/(8πρνωa³)，a 为球半径。力矩分母仅作尺度。相同物理时间的流动启动和周期声学到达时间不同，不把单一末窗差异解释为界面收敛阶。

```sh
export CUDA_VISIBLE_DEVICES="$FIRST_GPU"
for scale in 1 2 3; do
    name="D$((24*scale))"
    if [ "$scale" != 1 ]; then
        OMP_NUM_THREADS=4 python3 -B -m Benchmarks.SlidingInterface.sphere_fixture \
            --build "$CPU" --scale "$scale" --output "$OUT/$name"
    fi
    python3 -B -m Benchmarks.SlidingInterface.refinement --build "$TEST" \
        --scale "$scale" --package "$OUT/$name/sphere" --output "$OUT/study/$name"
done
```

对界面位置作独立对照时，另用 `--radius 24`。加密倍数自动作用于半径。若要跨过一圈，改用 `--steps 6284`，新建输出目录，并先估算开销。长程算例的 `after_startup` 按第 512s² 步之后的全部采样记录列出轴矩最小值、最大值和轴向力绝对峰值所在行。原始采样通常每 16 步一次，不能据此排除相邻奇偶步的差别。所有算例都应同时核对 `SI_EB_MIN`、`SI_CUMULATIVE` 和整体质量漂移。

## 封口圆柱的解析同心圆环

本节试验只改变两个端盘。用 `si.shape=2 si.cubic=0` 固定侧面的 40 格单侧三次拟合与周向两节点线性混合。球面、圆台、周期圆柱及默认研究入口的原算法不变。端盘沿 x 方向传递流体，不能按固壁解释。端面试验设置如下。

| 试验名 | 参数 | 端面算法 |
|---|---|---|
| `ref` | `si.coupled=0` | 同网格单域解析波参考 |
| `pair` | `si.disk_points=0` | 沿用双节点预测，40 格支撑 |
| `rings` | `si.disk_points=40` | 按同心圆环积分步内交弧，40 格三次拟合 |
| `compact` | `si.disk_points=20` | 相同交弧，20 格二次拟合，共享四象限和两端面的模板 |

非零 `si.disk_points` 仅供封口圆柱使用，自动选择侧面两节点。显式指定与之冲突的全局交弧、三次周向混合或直通都会报错。原有全局 `si.arcs` 与逐链端面选择分开记录。程序输出 `SI_DISK` 的支撑数和两端双向链路总数，`SI_QUADRANT` 的三个数为压缩模板数、动态拟合数和专用数组字节数，已计入 `SI_COST`。

**建表与传递。** 解析求出迁移链与端平面 x=±R 的交点，只有严格位于圆盘内的交点使用端面路径。棱线归侧面。第 b 个圆环覆盖半径区间 [b,b+1)，中心半径 r=b+½。每环均分为 4⌈πr/2⌉ 个角格，中心小圆盘有四个角格。支撑格来自对应的供体平面，并满足同侧与流体检查。交点确定角格和重叠份额，空间多项式在实际虚拟上游点评价。旋转坐标下的速度分量仍由原参考系变换处理。

压缩路径对相同半径和供体归属只建第一象限的拟合表。其他象限旋转网格索引、逆转评价坐标，两个端面共享静态权重。每个平面的物理状态独立更新。每一步按角格数和转向各计算一次相位与整步重叠系数，再结合链路在本环的角位置。守恒修正仍覆盖整个接收带。端面改变会经收支配平和流场传播影响侧面结果。

**验证。** 下面命令沿用上文的绝对路径变量，输出目录须全新。批量运行时同一 GPU 上顺序执行。先看 `pair` 到 `rings` 的几何差异，再看 `rings` 到 `compact` 的压缩影响。保留 40 格对照。

```sh
export CUDA_VISIBLE_DEVICES="$FIRST_GPU" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for mode in ref pair rings compact; do
    python3 -B -m Benchmarks.SlidingInterface.shear --build "$GPU" \
        --mode "$mode" --output "$OUT/shear/$mode"
done
python3 -B -m Benchmarks.SlidingInterface.axial --build "$GPU" --output "$OUT/axial"
for entry in rest10:1:.001 uniform10:2:-.001; do
    folder="$OUT/cap-ten/${entry%%:*}"
    args=${entry#*:}
    mkdir -p "$folder"
    (cd "$folder" && "$GPU/lbm3d_si_rotating" amrex.the_arena_init_size=134217728 \
        si.case="${args%:*}" si.spin="${args#*:}" si.steps=62832 si.shape=2 \
        si.cubic=0 si.disk_points=20 > run.log 2>&1)
done
python3 -B -m Benchmarks.SlidingInterface.stability "$OUT/cap-ten" --disk
for mode in pair rings compact; do
    python3 -B -m Benchmarks.SlidingInterface.refinement --build "$TEST" \
        --scale 1 --package "$OUT/D24/sphere" --shape 2 --disk-method "$mode" \
        --keep-slice --steps 512 --output "$OUT/loads/$mode"
done
```

- [剪切波](shear.py)在惯性系求三分量速度误差，以解析波末态全域 RMS 归一。网格和时间采用扩散标度。全域、侧面、端面、棱边和其余区域的末两档观测阶都须 ≥1.8。所有区域计入全域，不扣除单域误差。
- [轴向声脉冲](axial.py)沿正 x 传播。轴心和半径 9 各有三支探针。正负脉冲半差扣除无界面对照。透射以同点参考归一，回波端点判据沿用 SI04。24、48 步周期的相位均检查谱支撑。该平面波周向均匀，非轴对称误差另看剪切波。
- [长时检查](stability.py)采用静水正转和匀流反转，检查两种 AA 相位与末步。能量分区按离轴半径，包含端盘外轴向流体，不能当作端面专属能量。
- [旋转球](refinement.py)在相同网格与初始横流下检查 EB2 载荷和实际 AA 回读，整圈将步数改为 6284。可选 `--keep-slice` 保存末态 x 中剖面 `sample.tsv`，六列依次为惯性系 y、z、密度和三个速度分量。文件不包含三维全场或续算数据。

## 统一 20 点二次重构

封口圆柱试验用 `si.shape=2 si.cubic=0`。柱面支撑由 `si.side_points` 指定，缺省为 40。设成 20 时，封口圆柱的 `si.disk_points` 缺省为 20，显式传入其他端面支撑会报错。周期圆柱只设置 `si.side_points=20 si.cubic=0`。统一 20 点路径不接受周向三次、全局交弧、直通、球面或圆台。原有命令和默认 40 点路径保留。

| 封口圆柱的方法 | 柱面支撑 | 端面支撑 | 用途 |
|---|---:|---:|---|
| `rings` | 40 | 40 | 两节点柱面与解析圆环端面的基准 |
| `compact` | 40 | 20 | 相对 rings 单独考察端面 |
| `unified` | 20 | 20 | 相对 compact 单独考察柱面 |

柱面周向始终取相邻两个节点，先线性混合宏观量，再变换参考系并计算一次碰后分布。端面继续在各供体扇区分别计算碰后分布，然后按步内交弧份额加权。两者共用第一象限的 20 格单侧二次拟合与坐标映射。只旋转格点索引并逆转求值坐标，场分量保留原供体系。

- 静态权重按供体截面、拟合半径、内外归属和角格数复用。棱边斜链可能在端平面外取值，不强制合用柱身模板。旋转中心使用 y、z 各自的截面中心，适用于 192×160 矩形。
- 各轴向面保留自己的动态系数。周期圆柱沿轴向连续存放，每个象限单独拟合。双卡按本地宽度加两层轴向幽灵面分配，实际写入仍限所属位置。封口圆柱按实际供体平面建行。
- `SI_SIDE` 记录柱面支撑数、压缩静态模板数、动态拟合数和压缩数组字节数。40 点对照的后三项为零，实际占用计入 `SI_COST`。`SI_QUADRANT` 仍仅指端面。比较总开销时直接用 `SI_COST` 的计划数组总字节数。
- `si.accuracy=1` 中的 `SI_COMPACT_ERROR` 用二次场和节点标签检查四个象限、正负下标回绕、内外供体及轴向幽灵面。原 `SI_ACCURACY` 的局部空间阶只属于 40 点路径。完整推进的阶次用 `shear` 判断。

### 复现统一重构

沿用上文构建路径及 D24 包，另设全新目录 `RUN`。下列命令可顺序执行。本节的两卡测试仅用于周期圆柱单、双秩对照。各脚本会核对实际支撑及采样配置。

```sh
export CUDA_VISIBLE_DEVICES="$FIRST_GPU" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir "$RUN"
(cd "$RUN" && "$GPU/lbm3d_si_rotating" amrex.the_arena_init_size=134217728 \
    si.accuracy=1 > accuracy.log 2>&1)
for method in rings compact unified; do
    python3 -B -m Benchmarks.SlidingInterface.shear --build "$GPU" \
        --mode "$method" --output "$RUN/shear-$method"
    python3 -B -m Benchmarks.SlidingInterface.refinement --build "$TEST" \
        --package "$OUT/D24/sphere" --scale 1 --shape 2 --disk-method "$method" \
        --steps 6284 --keep-slice --output "$RUN/turn-$method"
done
for method in pair unified; do
    python3 -B -m Benchmarks.SlidingInterface.shear --build "$GPU" --periodic \
        --mode "$method" --output "$RUN/periodic-$method"
done
python3 -B -m Benchmarks.SlidingInterface.tail --build "$GPU" --paired --output "$RUN/wide"
python3 -B -m Benchmarks.SlidingInterface.tail --build "$GPU" --paired --amplitude 0.0005 \
    --output "$RUN/wide-half"
python3 -B -m Benchmarks.SlidingInterface.axial --build "$GPU" --output "$RUN/axial"
for entry in rest:1:.001 uniform:2:-.001; do
    label=${entry%%:*}
    args=${entry#*:}
    mkdir -p "$RUN/slow/${label}1" "$RUN/drift/${label}10" "$RUN/caps/${label}10"
    (cd "$RUN/slow/${label}1" && "$GPU/lbm3d_si_rotating" amrex.the_arena_init_size=134217728 \
        si.case="${args%:*}" si.radius=54 si.spin=0.00011111111111111112 si.steps=56556 \
        si.cubic=0 si.side_points=20 > run.log 2>&1)
    (cd "$RUN/drift/${label}10" && "$GPU/lbm3d_si_rotating" amrex.the_arena_init_size=134217728 \
        si.case="${args%:*}" si.spin="${args#*:}" si.steps=62832 si.cubic=0 si.side_points=20 > run.log 2>&1)
    (cd "$RUN/caps/${label}10" && "$GPU/lbm3d_si_rotating" amrex.the_arena_init_size=134217728 \
        si.case="${args%:*}" si.spin="${args#*:}" si.steps=62832 si.cubic=0 si.side_points=20 \
        si.shape=2 si.disk_points=20 > run.log 2>&1)
done
python3 -B -m Benchmarks.SlidingInterface.stability "$RUN/slow" --slow --side 20
python3 -B -m Benchmarks.SlidingInterface.stability "$RUN/drift" --side 20
python3 -B -m Benchmarks.SlidingInterface.stability "$RUN/caps" --disk --side 20
export CUDA_VISIBLE_DEVICES="$FIRST_GPU,$SECOND_GPU"
for entry in 20:.001 20:-.001 40:.001; do
    python3 -B -m Benchmarks.SlidingInterface.parallel --build "$GPU" \
        --side "${entry%:*}" --spin "${entry#*:}" --output "$RUN/p-${entry%:*}-${entry#*:}"
done
```

`tail --paired` 采用沿 y 方向的平面脉冲，绕 x 轴非轴对称。输出的 `linear` 为柱面 40 点，`unified` 为柱面 20 点。两个观测点分别取局部反向量及透射量，各自与同采样规则的单域参考比较。长时间窗包含远侧散射。端面 `axial` 另测轴向穿透。只有窗口与频谱均可分辨才报告相位。

## 原有单域参考

| 文件 | 检查范围 |
|---|---|
| [frame.py](frame.py) | 绕 x 轴的绝对与相对速度变换、局部碰撞及 Guo 半步修正。只计算单点量。 |
| [cylinder.py](cylinder.py) | 圆柱侧面及两端面分区，给定转角下的重叠面积、双向传递和伴随关系。 |
| [periodic.py](periodic.py) | 单域均匀流、六面周期、固定网格。写出两个用户输入文件及探针坐标，读取逐步探针和全域归约。 |

在仓库根目录执行离线测试，只需 Python 标准库。

```sh
python3 -B -m unittest Benchmarks.SlidingInterface.test_operators Benchmarks.SlidingInterface.test_periodic
```

要用已安装的生产程序复核周期参考，先让 `periodic.write_inputs` 在空目录生成输入。用该目录作工作目录，依次运行 `exaflow_preprocess --config preprocess.inputs` 和 `exaflow --config run.inputs`，将求解日志保存为 `solver.log`。将目录、相同的初始速度和步数传给 `periodic.read_metrics`。跨分区复跑时每组使用独立目录。

此对照没有旋转区域或跨界面输运。探针一致性只覆盖固定单域路径，双域路径的验证范围见上表。

## 20 点替代资格试验

[qualification.py](qualification.py) 比较无交界面的单域、40 点和 20 点三组。统一旋转角速度为 0.001，柱面周向两点线性插值。封口圆柱的两端采用解析圆环交弧。保持求解器和原有 SI01～SI06 的验收线不变。以下是单独决定能否退役 40 点的工程筛选，出现超线时保留对照和原始记录。见[本次结果](RESULTS.md#20-点替代资格试验)。

使用上文关闭测试钩子的 GPU 构建和新输出目录，每次运行占用一张卡。设 `RUN` 为新目录的绝对路径。退出码非零时先核对 `complete.json` 与 `report.json`，区分执行中断和判据失败。已完成的组可省略 `--build` 在原目录离线分析，脚本不会覆盖已有报告。

```sh
export CUDA_VISIBLE_DEVICES="$FIRST_GPU" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for study in vortex tones sphere; do
    python3 -B -m Benchmarks.SlidingInterface.qualification "$study" \
        --build "$GPU" --output "$RUN/$study" || break
done
```

- **涡穿越**。周期圆柱，1850 步。分别扣除本组无涡匀流，再减单域响应。固定 x = 0.5，在 z = ±48.5、±64.5 的整行取均值，并在每行 y = ±31.5 取点。入界 250～775 步、出界 1100～1800 步及全程的最大单点附加压力 RMS 均须在初始涡心压差的 1% 内。末态涡量峰值、环量和扰动能的相对差各不超过 1%，涡心偏移不超过 0.1 格。行平均特征量仅供诊断。
- **多频声波**。在 SI04 宽域内分别发射波长 16、24、32 格的高斯调制波包，中心 y = −108，标准差 12 格。正负激励作半差。按 SI04 两种采样读 A、B，入射窗为 25～191 步，透射窗为 68～238 步，按各载频投影。记录波包可辨性、窗端状态、相对单域透射幅值差和相位差。A 点 32～768 步反向特征减单域后的 L2 除以入射 L2，长窗包含后续散射。上述数值仅供后续对比，不设考核阈值。
- **旋转球**。封口圆柱 R18，D24，来流沿 +y，速度 0.04。三组都用半格反弹壁。记录固定外域压力 (ρ−1)/3，沿 ±y、±z 取 ±32.5，沿 ±x 取 ±21.5，其余坐标为 0.5。取 513～2560 和 4237～6284 步，各自去均值、加 Hann 窗、核对能量归一化。频带用离散谱序号 4～15、16～42、43～85，频率单位为每步 1/2048。单域带内最大幅值达到该探针该窗单域非直流峰值的 1% 才参与比较。每探针每窗至少一带可辨。20 点对 40 点的各可辨频带 RMS 差须在 ±0.5 dB 内。另检查 20 点独有、两窗同一频点重复出现的超线局部峰。单域和 40 点都保留，便于判断变化方向。

## 端面极坐标双线性试验

仅研究程序显式设置 `si.shape=2 si.cubic=0 si.side_points=40 si.disk_points=20 si.polar=1` 时启用。柱面周向仍取相邻两点。对照 `rings`、`compact` 固定柱面 40 格支撑，端面分别用原 40、20 格重构。保留原默认行为。见[试验结论](RESULTS.md#端面极坐标双线性试验)。

- 端面交点只判定切链归属。按旧时刻笛卡尔虚拟上游点的半径在两个相邻半整数圆环之间做线性插值。偶数横向格数下，最近点半径为 √0.5。最外侧增加半径 R+0.5 的辅助环，斜链不截断。所有支撑格须为同侧有效流体。
- 每个环使用自身的角间距。每个时刻取相邻两个角节点，通过 `phaseShift` 对一步内的线性权重积分，跨节点时每环最多访问三个供体。角向节点按四象限映射，端面间共用静态模板，四个供体平面的值独立。
- 首次采样沿用 20 格二次 QR 的常数项。每个节点只缓存一组宏观量，在供体坐标轴下先还原惯性速度，插值后转入接收系并计算一次碰后分布。原 20/40 点方法在共同上游点分别预测、计算碰后分布再按交弧份额求和。两者使用相同的 AA 写回和五分量修正。
- `SI_POLAR` 记录径向区间表数、第一象限模板数、完整节点数、端面数组字节数。此时 `SI_QUADRANT` 三项为零。`SI_DISK 20` 只说明首次采样支撑数，不能单独判别方法。
- 以下各命令使用新目录，按当前工作站条件串行即可。各项独立判定。极坐标剪切波脚本写出失败报告后返回非零，保留该结果。频谱比较要求候选分别对两个对照、两个对照之间均满足前述可辨频带限制。

```sh
export CUDA_VISIBLE_DEVICES="$FIRST_GPU" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir "$RUN"
python3 -B -m Benchmarks.SlidingInterface.axial --polar --build "$GPU" --output "$RUN/axial"
python3 -B -m Benchmarks.SlidingInterface.qualification caps --build "$GPU" --output "$RUN/caps"
for mode in rings compact polar; do
    python3 -B -m Benchmarks.SlidingInterface.shear --mode "$mode" \
        --build "$GPU" --output "$RUN/shear-$mode" || break
done
```

开销对照用同一程序与同一卡，关闭压力输出，D24 半格壁，参数 `si.case=6 si.steps=512 si.spin=.001 si.inflow=.04 si.radius=18 si.shape=2 si.cubic=0 si.side_points=40`，分别指定 `si.disk_points=40`、`si.disk_points=20`、`si.disk_points=20 si.polar=1`。每次使用独立工作目录并设置 `amrex.the_arena_init_size=134217728`。三轮循环轮换首个方案，从 `SI_COST` 取计时区段均值的中位数。

## 端面梯度修正试验

沿用[极坐标双线性](#端面极坐标双线性试验)的径向分环、每环角距、步内扫角和同侧支撑。显式指定 `si.gradient=1`，要求同时设置 `si.polar=1 si.disk_points=20 si.shape=2 si.side_points=40 si.cubic=0` 以复现本次对照。原方案的默认设置不变。

`PolarPlan` 额外读取同一二次拟合的两行导数权重。每次读取支撑格同时累加节点值及两个方向的导数。把导数方向从第一象限转回供体坐标轴，并补上刚体速度的导数。各速度分量仍在供体轴下表达。旋转侧惯性速度的修正项为 ∂y u_z 加 ω、∂z u_y 减 ω。对每条端面链，令 s 为旧时刻在供体系的虚拟上游位置，dᵢ = s − xᵢ，gᵢ 为节点 xᵢ 处的梯度。尖括号表示按原极坐标权重对两环合在一起求平均，分别对各宏观量应用

```text
f* = ⟨f⟩ + (⟨g·d⟩ + ⟨g⟩·⟨d⟩) / 2
```

一次遍历累加各项，修正后转换到接收系并计算碰后分布。对于精确仿射数据，两个梯度项共同消除插值点偏移。精确二次场仍有 −⟨d⟩ᵀ H ⟨d⟩ / 2 的残差，H 为该场 Hessian。整体阶次沿用五区的完整推进检查。界面配平和实际 AA 收支检查不变。

`SI_GRADIENT` 记录导数模板数、动态梯度节点数及新增字节数，已包含在 `SI_POLAR` 和 `SI_COST` 的计划字节中。原双线性和两种多项式对照不分配这些数组。下列命令分别使用新目录。沿用前节三种对照，原双线性剪切波为已知未过门槛的负对照，保留报告。

```sh
export CUDA_VISIBLE_DEVICES="$FIRST_GPU" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir "$RUN"
python3 -B -m Benchmarks.SlidingInterface.shear --mode gradient --build "$GPU" --output "$RUN/shear-gradient"
python3 -B -m Benchmarks.SlidingInterface.axial --gradient --build "$GPU" --output "$RUN/axial"
python3 -B -m Benchmarks.SlidingInterface.qualification gradient --build "$GPU" --output "$RUN/gradient"
```

轴向试验包含单域与四种耦合方案的正负脉冲。旋转球五组各连续推进 12568 步，按 6284 步偏移分两圈分析。单域给出每窗可辨线，四种耦合方案按顺序两两比较。每圈分别报告六对结果及持续新增峰，已知弱带不作等价性判断。开销沿用上节方法，增加梯度组，四轮轮换每组在每个位置各出现一次，取各组中位数。见[本轮结果](RESULTS.md#端面梯度修正试验)。

## 柱面梯度修正两点插值试验

`si.side_points` 指拟合节点的同侧支撑格数。这里的柱面每条链只读两个相邻的周向节点，保持 `si.cubic=0`。试验限于同轴匀速、偶数横向尺寸的周期圆柱和封口圆柱。封口对照固定 `si.disk_points=20 si.polar=1 si.gradient=1`，用同一套端面梯度修正。各开关均须显式选择，保留旧路径。

| 方法 | 柱面参数 | 用途 |
|---|---|---|
| `gradient` | `si.side_points=40` | 上轮柱面基线 |
| `side20` | `si.side_points=20` | 同支撑的完整二次拟合 |
| `side_curvature` | `si.side_points=20 si.side_curvature=1` | 补充一个径向二次系数 |

柱面和端面共用前节的梯度修正表达。柱面单环不能夹住偏离它的径向取值点。记 s 为旧时刻供体坐标，n 为 s 的径向单位向量，nᵢ 为节点径向单位向量。径向版在同一次 20 格遍历中，把原拟合的三个二次系数投影为每个宏观分量的 κᵢ = nᵢᵀ Hᵢ nᵢ / 2。再给共用表达加上 ⟨κ⟩ (n·⟨d⟩)²。该项补偿主要径向误差，不能精确再现任意二次场。端面不加此项。`SI_SIDE_GRADIENT` 依次记录导数模板数、动态节点数、导数增量字节、径向模板数、动态径向项数及径向增量字节。增量已计入 `SI_SIDE` 与 `SI_COST`，不重复相加。

```sh
export CUDA_VISIBLE_DEVICES="$FIRST_GPU" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir "$RUN"
python3 -B -m Benchmarks.SlidingInterface.shear --mode side_curvature --periodic --build "$GPU" --output "$RUN/periodic"
python3 -B -m Benchmarks.SlidingInterface.shear --mode side_curvature --build "$GPU" --output "$RUN/closed"
CUDA_VISIBLE_DEVICES="$FIRST_GPU,$SECOND_GPU" python3 -B -m Benchmarks.SlidingInterface.parallel --side 20 --correction side_curvature --build "$GPU" --output "$RUN/parallel"
python3 -B -m Benchmarks.SlidingInterface.qualification curvature --build "$GPU" --output "$RUN/curvature"
```

柱面纯梯度在周期和封口圆柱上均未达二阶，现已退役。旧参数 `si.side_gradient=1` 单独使用会报错。与 `si.side_curvature=1` 并用的旧命令仍运行径向二次版。端面 `si.gradient=1` 保留。现行 `curvature` 是单域、原 40/40 及表内三组，共五组，逐圈各六对。全部通过才记为通过。`against_controls` 单列两个 20 格方案与 `gradient`、`rings` 的两圈结果。原 `sides` 六组十对及失败判定在[历史试验](RESULTS.md#柱面梯度修正两点插值试验)中保留，按该批归档的旧程序和脚本重放。

## 闭合解析回转面

[Meridian.H](../../Source/SlidingInterface/Meridian.H) 的母线以格距为单位，轴向坐标 x 相对域中心，r 为到 x 轴的距离。闭合面轴向范围为 [−R, R]。仅球面、扁椭球面没有端盘。圆锥的尖端半径为零，不生成零面积端盘。

| `si.shape` | 母线 | 端部 |
|---|---|---|
| 1 | r² = R² − x² | 两极 |
| 2 | r = R | 两端盘 |
| 3 | r = R + x/8 | 两端盘 |
| 4 | r = 9√(R² − x²)/8 | 两极 |
| 5 | r = (R − x)/2 | 负 x 端盘、正 x 锥尖 |

`si.surface=1` 对应 `normal`，每个宏观分量保留值、三向梯度和 ½nᵀHn。`si.surface=2` 对应 `spatial`，保留完整十项。两者均从 20 个同侧完整流体格拟合，静态 QR 额外加入三个格点奇偶列，仅将所需的多项式权重上传设备。共享角点按所在面片分别取法向。压缩式在切向内插后补偿平均偏移的法向二次项，不能精确再现所有二次项。旧 40 格截面三次拟合仍由 `si.surface=0` 选择。周期圆柱沿用原有独立路径。

`Surface.H` 对每个旧时刻上游点按供体平面和 4r² 去重，投影到最近面片并取相邻两环。每环角点数为 4 max(1, ⌈πr/2⌉)，动态评价只读两个相邻角点。四象限共用静态模板，各象限保留独立场值。闭合面限单层、固定轴、等步长。无壁 SI02 和球形界面上的 D24 半格壁支持单卡和双卡分片验证。EB2 及三方声学验收限单卡。切链两端要求完整流体格。转速和横向留隙按母线的最大半径检查。极区同侧支撑不足时建表失败，不跨界面借点。

以下命令使用上文的独立构建和新输出目录。每个命令保留自己的失败状态，失败后单独执行其他独立试验。长测先建立 `rest10` 与 `uniform10` 两个子目录。声学组退出码非零时保留原报告，不能将其中的一对通过写成整组通过。

```sh
export CUDA_VISIBLE_DEVICES="$FIRST_GPU" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for shape in 1 2 3 4 5; do
    python3 -B -m Benchmarks.SlidingInterface.shear --build "$GPU" --mode normal \
        --shape "$shape" --output "$RUN/shear-$shape"
done
for item in rest10:1:0.001 uniform10:2:-0.001; do
    folder="$RUN/long/${item%%:*}"
    args=${item#*:}
    mkdir -p "$folder"
    (cd "$folder" && "$GPU/lbm3d_si_rotating" amrex.the_arena_init_size=134217728 \
        si.case="${args%:*}" si.spin="${args#*:}" si.steps=62832 si.cubic=0 \
        si.shape=1 si.surface=1 >run.log 2>&1)
done
python3 -B -m Benchmarks.SlidingInterface.stability "$RUN/long" --surface 1
python3 -B -m Benchmarks.SlidingInterface.axial --build "$GPU" --surface-shape 1 --output "$RUN/pulse"
python3 -B -m Benchmarks.SlidingInterface.qualification meridian --build "$GPU" --output "$RUN/spectrum"
```

- `shear` 以 96s² 步、R=12s 比较 s=1、2、3，按中细两档全场和各分区的最低阶 1.8 筛选。指定 `--shear-windows 2` 会将物理时间和解析衰减时间同时加倍，不能混用两种时窗。球面和椭球面分赤道、极区、过渡带和其余区域。直母线分侧面、端盘、棱边和其余区域，锥尖计入棱边。
- `SI_SURFACE` 记录方法、规范象限节点数、唯一空间查询数、动态矩记录数和三维表逻辑字节。`SI_SURFACE_FIT 20 13` 标识支撑格和建表列数。`SI_SIDE 40 0 0 0` 表示未建立紧凑柱面表。实际方法由前两项标识。设备峰值另行采样。
- `meridian` 在 R18 球形界面、D24 旋转球及半格壁条件下，比较单域、40 格周向两点、20 格完整三维二次和 20 格法向压缩。单域给出可辨频带。其余三方案逐对验收，仍执行每窗覆盖、±0.5 dB 和持续新增峰判据。省略 `--build` 可在同一目录只读重放已有报告。EB2 对照另由 `run --eb` 执行，不能将半格壁频谱认作 EB2 声学验收。

### 完整供体环的角向滤波

`RingFilter.H` 是闭合回转面的可选研究路径。默认关闭。它不改变物理格归属、原有重构支撑、两点相位插值及后续守恒修正。每步在拟合之后、相位插值之前，按整环对供体多项式的各列做周期卷积。三维拟合先将导数表达在接收该列的象限，速度分量仍用同一供体坐标。按环点数复用静态权重。每个秩只处理已有的完整供体环，复用原平面交换。N 点环的直接卷积每列需要 N² 次加权累加。开启后增加独立输出缓冲，按计划分配并跨步复用。见[实测开销与换秩检查](RESULTS.md#滤波的独立检查与代价)。

对于 N 点环上的整数阶 m，保留 m ≤ 3 或 16m ≤ N 的分量。其余分量中 8m ≥ N 时增益为 0，中间用 t=16m/N−1 和 1−10t³+15t⁴−6t⁵ 过渡。16 和 8 指每个角向波长的节点数，不能当作笛卡尔格距或实际工况的频率上限。极区的小环优先保低阶。禁用于不完整供体环、周期圆柱、端面混合旧路径和单域参考。

直接运行用 `si.ring_filter=1`。每秩一行 `SI_RING_FILTER`，依次记录秩号、版本、通带和阻带边界、强制保留阶、环数、节点数与附加逻辑字节。该内存已计入 `SI_COST`，不再重复相加。换秩断点绑定滤波身份。默认组和滤波组必须分目录，旧记录须按原配置回放。

```sh
python3 -B -m Benchmarks.SlidingInterface.qualification meridian_filtered --build "$GPU" --output "$RUN/spectrum-filtered"
python3 -B -m Benchmarks.SlidingInterface.qualification meridian_filtered --output "$RUN/spectrum-filtered"
python3 -B -m Benchmarks.SlidingInterface.axial --build "$GPU" --surface-shape 1 --ring-filter --output "$RUN/pulse-filtered"
```

`meridian_filtered` 的单域不变，另三种重构均开启同一滤波。两组的可辨线、两窗和判据一致，分别报告结果。上文的五型 `shear` 命令可加 `--ring-filter`。长测为两个算例都加 `si.ring_filter=1`，分析命令同时加 `--ring-filter`。下文闭合面 `parallel` 和 `restart` 也支持 `--ring-filter`。每组使用新目录。

**独立过波。** 带测试钩子的构建运行空转域正负平面波，分别通过原法向压缩、相同重构加角向滤波和无界面单域。波长取 16、24、32、96 格，各运行 256 步。六探针取正负半差，核对初值和第 24 至 127 步的相对 L2。+y 上以已知对流波频率拟合常数、余弦和正弦，复幅与单域比较。各波长的幅相和相对误差仅记录，不参与验收。该检验与宽域 SI04 独立，补充对短波衰减的检查。

```sh
python3 -B -m Benchmarks.SlidingInterface.qualification transverse --build "$TEST" --output "$RUN/transverse"
python3 -B -m Benchmarks.SlidingInterface.qualification transverse --output "$RUN/transverse"
```

### 闭合面的分片验证

`si.slab=1` 可用于无壁 SI02，或球形界面下的 D24 半格壁 SI06。每个进程持有一个轴向分块。相邻分块额外建立一层切链，以便 AA 旧偶步在前驱所在的进程写回。旧奇步由接收者写回。只有接收格的所有者计入切链、受修正格数和转动惯量。旧态矩交换深度由本地模板最远支撑格决定，全体进程取最大值。闭合面只在内部接缝处按最大半径加 5 格支撑半径限定交换范围，单卡省去该交换。周期圆柱仍交换两端的完整平面。双卡的 `SI_COST` 报告每秩发出的旧态矩字节，不含 AMReX 自身缓冲或协议开销。

`SI_SLAB` 依次记录全局起始平面、本地宽度、交换深度、模板中的远端支撑格引用数、属于本秩的跨秩切链数、本秩拥有的全部切链数、全局受修正格数与转动惯量。脚本独立按解析体积和 D3Q19 邻接关系计数，要求各分块恰好覆盖一次。闭合面在头两步及末两步对照 48 个平面，覆盖全部方向。成功后删除临时分布文件，保留逐平面摘要、拓扑和日志。与生产分区、EB2、分层和续算分别验收。

`--sphere` 采用 R18 球形界面和 D24 半格壁，初始横流 0.04，不叠加 SI02 的轴向密度扰动。旧偶步按物理接收格判定流固并取反射源。六探针分别从所属分块读取，沿用同一时刻、同一位置。每步对照压力时序，另用导出的物理分布复算四个时刻的压力。分片单卡与双卡的分布和压力要求完全相同。壁面载荷按进程相加，归约绝对差限 10⁻¹¹。输出故障检查在载荷归约后进行。可将 65 步改成 12568 步验证双圈。分片和普通单卡的收支求和次序不同，另行比较它们的声谱。

```sh
export CUDA_VISIBLE_DEVICES="$FIRST_GPU,$SECOND_GPU" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 -B -m Benchmarks.SlidingInterface.parallel --build "$GPU" --shape 3 --surface 1 --output "$RUN/frustum"
python3 -B -m Benchmarks.SlidingInterface.parallel --build "$GPU" --shape 1 --surface 2 --spin=-0.001 --output "$RUN/sphere-reverse"
python3 -B -m Benchmarks.SlidingInterface.parallel --build "$GPU" --shape 1 --surface 1 --sphere --steps 65 --output "$RUN/wall"
```

### 双域换秩续算

仅在启用 `LBM_ENABLE_TEST_HOOKS=ON` 的独立 `lbm3d_si_rotating` 验证程序中使用。保持本次已分配的两张卡可见，按下列指令从源码树根目录运行，每次使用新的输出目录。

```bash
python3 -B -m Benchmarks.SlidingInterface.restart --build "$TEST_BUILD" --output "$OUT/restart"
python3 -B -m Benchmarks.SlidingInterface.restart --build "$TEST_BUILD" --output "$OUT/restart-turn" --two-turns
```

第一条用于日常快测，运行到第 65 步。先单卡保存第 31 步并用双卡恢复，再双卡保存第 32 步并用单卡恢复。第二条用于跨整圈验证，取第 6283、6284 步交接，终点为第 12568 步，角速度绝对值为 0.001。两条指令各自运行连续对照。另用 `--spin=-0.001` 核对反转。

- `si.save_state` 指定尚不存在的目录，`si.resume_state` 指定已发布的断点。两域同时完成当前步后按全局 x 面写出全部 19 个有效 AA 槽，包括当前非活动区。每个域有独立的 MPIO 文件。最后发布的 `Complete` 绑定域角色、两份归档身份、全局步、表示方式、运动与几何参数和收支历史。缺失标记、转向不符、无效步号或数据校验失败都拒绝续跑。
- `si.steps` 是目标全局步，必须大于已保存步。两域按当前 AMReX 分区读回原始槽。奇步由求解器完成周期 Halo 填充，运动相位从全局步恢复。此结论限于两个完整的全周期单层域。生产输入和生产断点格式不变。
- `si.verify_from=K` 在连续对照中额外输出 K 到 K+4 步，以覆盖两个交接点。每个交接点逐一核对恢复瞬间、后续一两步和末两步的物理分布与分域原始槽摘要。独立读取每个有效槽，不复用保存时的打包函数。六探针按全局步逐值核对，壁面载荷沿用绝对差 10⁻¹¹。闭合分片的核验在两种卡数下都按相同两个半域累加，恢复前后收支历史和终态统计要求完全一致。
- 成功核验每段输出后释放临时截面。保留 `checks.json`、各段日志、原始槽摘要和两个可恢复的断点，直到完成归档校验。双域续算回归不替代三方声学、运动 EB2、分层或工程工况验收。

### 旋转球频谱诊断

半格壁双圈试验用六探针的单域时序确定可辨频带，逐对比较耦合方法。每个频窗还检查新增局部峰，包括最高可辨频率对应的逐步正负交替分量。两窗持续出现新增峰即不通过。初态检查独立核对速度，常规 SI02 取 (0.01, 0.026, −0.013)，D24 半格壁应有 435160 个有效格。EB2 标记不能混入半格壁记录。

以下单卡控制试验各用新目录，将输出保存到各自的 `run.log`。固定 `si.shape=1 si.radius=18 si.cubic=0 si.steps=12568 si.pressure_trace=1 si.inflow=0.04`。

- 同来流静止对照使用 `si.case=6 si.spin=0`，单域加 `si.coupled=0`，双域加 `si.coupled=1 si.surface=1`。
- 去球空转对照使用 `si.case=2 si.spin=0.001 si.coupled=1 si.surface=1`。该非零来流选项只在本球形界面的六探针试验生效。
- EB2 对照使用带钩子的构建，指定 `si.case=6 si.spin=0.001 si.coupled=1 si.eb=包路径`，分别运行 `si.surface=0` 和 `si.surface=1`。未建立运动 EB2 的单域参考。此处以 40 格方法定可辨线，不能替代半格壁方法间的验收。

母线、精度、守恒、声学未通过项及证据索引见[本轮结果](RESULTS.md#一般解析回转面与二阶守恒滑移插值)。

## 可变松弛时间与非平衡应力

仅用于独立研究目标 `lbm3d_si_rotating`。参数 `si.tau` 为分子松弛时间，`si.cs` 为 Smagorinsky 系数。默认 `(1,0)` 保留原有实现。其余组合只支持单进程、单层球面、固定 x 轴、相同格距和时间步，限 SI01、SI02、D24 半格壁 SI06、行进剪切波及相应单域对照。双域需要 `si.shape=1` 和 `si.surface=1` 或 `2`，角向滤波通过 `si.ring_filter=1` 显式打开。EB2、分片与断点在新路径上拒绝启动。参数校验范围 $0.5<\tau_0\le 1$、$0\le C_s\le 0.16$，已测组合见[本轮记录](RESULTS.md#可变松弛时间下的球形滑移界面)。

### 同一步的碰撞与迁移

1. 两域先读取 AA 旧态。以半步惯性力恢复物理速度，调用现有 [Smagorinsky 策略](../../Source/LBM3D/Smagorinsky.H)求各供体的 $\tau_{\mathrm{eff}}$，使用[原碰撞公式](../../Source/LBM3D/Collision.H)得到 $f_q^*$。单域、普通迁移、半格反弹和独立收支使用各自实际碰撞结果。
2. [Stress.H](../../Source/SlidingInterface/Stress.H) 在供体坐标中取 $K=\sum_q c_q c_q^T(f_q^*-f_q^{eq}-G_q/2)$，其中 $G_q$ 为不含松弛因子的 Guo 源项。该矩已包含供体的松弛，等于 $(1-1/\tau_{\mathrm{eff}})[\Pi^{neq}+(uF^T+Fu^T)/2]$。传递过程不除以 $1-1/\tau$，不在接收端重复松弛。
3. `Surface.H` 在初始化时按距离和满秩要求选同侧 64 格，宏观量与六个应力分量共用支撑索引。宏观量用十项二次基，法向压缩只保留五个系数。应力另做四项仿射拟合，保留 SI10 距离权重。两者使用同一几何、旧时刻和虚拟上游点。完整供体环滤波开启时，两组系数均滤波。场值由每侧四个象限分别采样。
4. `Interface.H` 将张量变换为 $QKQ^T$，用接收系物理速度计算二阶 Hermite 项和递推三阶奇项。只对穿越界面的入射方向重构。沿用五分量配平、正性检查、AA 回读和 FP32 存储舍入预算。

### 有限转角下的惯性系收支

令 $J(y,z)=(-z,y)$，$\theta$ 为每步几何转角，$R_n$ 为从转子到惯性系的旋转。令 $s=\sin\theta$、$c=\cos\theta$、$T=s/c$、$B=s^2/[c(1+c)]$。[Pose](../../Source/SlidingInterface/Transfer.H) 对横向分量采用

$$
v=R_n^T U-s Jr,\quad F/\rho=-2T Jv+2B r,\quad
v=(I+T J)^{-1}(j/\rho+B r).
$$

对格子方向 $e$，下一步惯性系横向动量列为 $c[R_{n+1}(r+e)-R_n r]$，与两物理位置间的弦平行。故每条链在两端的轴矩相等。按碰后分布求和恢复旧态惯性动量。几何推进及半格壁仍使用实际转角 $\theta$。该离散只用于可变松弛路径，对所有测试流场使用同一表达式。

### 复现与判读

以下沿用前述带钩子构建和空目录约定，每次只选一张空闲卡。两个十转任务可以在不同 GPU 各运行一个，保持目录隔离。

```sh
set -eu
export CUDA_VISIBLE_DEVICES="$FIRST_GPU"
OUT="$RUN/tau-study"
mkdir "$OUT"
EXE="$TEST/lbm3d_si_rotating"
(cd "$OUT" && "$EXE" amrex.the_arena_init_size=134217728 si.accuracy=1 > accuracy.log 2>&1)
python3 -B -m Benchmarks.SlidingInterface.shear --mode normal --shape 1 --ring-filter --tau .501527887 --build "$TEST" --output "$OUT/dns"
python3 -B -m Benchmarks.SlidingInterface.shear --mode normal --shape 1 --ring-filter --tau .500144 --cs .16 --build "$TEST" --output "$OUT/les"
python3 -B -m Benchmarks.SlidingInterface.shear --mode ref --shape 1 --tau .500144 --cs .16 --build "$TEST" --output "$OUT/ref"
for row in rest10:1:.001 uniform10:2:-.001; do
    name=${row%%:*}
    args=${row#*:}
    mkdir "$OUT/$name"
    (cd "$OUT/$name" && "$EXE" amrex.the_arena_init_size=134217728 si.case="${args%:*}" si.spin="${args#*:}" si.steps=62832 si.shape=1 si.surface=1 si.ring_filter=1 si.tau=.500144 si.cs=.16 > run.log 2>&1)
done
python3 -B -m Benchmarks.SlidingInterface.stability "$OUT" --surface 1 --ring-filter --tau .500144 --cs .16 > "$OUT/stability.json"
python3 -B -m Benchmarks.SlidingInterface.qualification transverse --build "$TEST" --tau .500144 --cs .16 --output "$OUT/waves"
```

- `SI_FRAME_BALANCE` 独立按弦位移检验逐方向动量、两端轴矩和逐源求和。`SI_STRESS_MOMENTS` 以十二组制造解检验碰撞、六分量旋转、逐方向二阶与三阶项、零阶至二阶矩。两者误差要求小于 $10^{-12}$。`SI_STRESS_RINGS` 独立测量两侧异号二次张量场的六分量均方根误差。
- 行进剪切波分别使用单分量正弦波与圆偏振波。后者 $|S|=|k|A$，在格子单位下有 $A'=-|k|^2(\nu+C_s^2 |k|A)A$。按各自解析振幅归一，半径 12、24、36，步数 96、384、864。各分区中细网格实测阶须达到 1.8。十转和横波沿用原判据。
- `SI_TAU` 是中心暂存盒非固体格的抽样最小、最大值，不代表全域全时刻极值。`SI_STRESS_FIT 64 4 3` 标明同侧支撑数、应力基维数和最高 Hermite 阶。`SI_RELAXATION` 后两项是暂存盒与应力系数字节，须另加到 `SI_COST` 的计划和宏观场上。`SI_SURFACE` 及 `SI_RING_FILTER` 已包含在计划中。

### 剪切波延时检查

当改变应力重构、角向滤波或供体权重时，在相同三网格和物理参数下分别运行原时长与 `--shear-windows 2`，两次使用独立的输出目录。延时检查将三网格步数分别增到 192、768、1728。比较每项中细网格阶次、R36 分区峰值和 RMS。两个窗口都按原 1.8 判据检查，单个窗口通过不能证明长期二阶。原 SI10 和 SI11 的超线记录见[验证记录](RESULTS.md)。

### 球形研究域的紧凑缓冲

在固定半径、中心对齐的偶数格域内，每个 $(j,k)$ 行只存两个起点、球内半宽和球壳内外半宽。`Accuracy.H`在初始化时一次建表，随后复用同一布局。完整碰后分布按方向连续，包含半径 $R+3$ 内的格点，覆盖独立回读所需的两次 D3Q19 跳跃。六分量应力只在 $[R-5,R+5]$ 支撑带内存放，随同一格一起读取。单域不分配应力数组。松弛时间仍保留原中心盒，统计范围不变。

`SI_PACKED` 依次记录碰后分布格数 $N_f$、应力格数 $N_K$ 和行数 $N_r$。令 $L=2(R+6)$，暂存字节为 $8(L^3+19N_f+6N_K)+20N_r$，另计应力系数和界面计划。[日志校验](run.py)独立按八个卦限的格心计数，老对照未写此标记时仍须满足原 26 分量整盒的字节数。三网格报告拒绝混用新旧布局。

### 半格壁声压复核

用上面的带钩子验证构建，三次都设 `si.case=6 si.shape=1 si.radius=18 si.cubic=0 si.spin=.001 si.inflow=.04 si.steps=6284 si.pressure_trace=1 si.tau=.500144 si.cs=.16`，按下列顺序在新目录中分别运行。

| 方法 | 额外参数 |
|---|---|
| 单域旋转壁 | `si.coupled=0` |
| 双域法向压缩 | `si.coupled=1 si.surface=1` |
| 双域法向压缩并滤波 | `si.coupled=1 si.surface=1 si.ring_filter=1` |

每份日志用 [qualification.trace](qualification.py) 读取 6,284 步及初值的六通道压力，按表中顺序交给 `compare_traces`。分别报告 `delta_db`（滤波对未滤波）和 `new_db`（滤波对单域）。转子半格壁的 `SI_WALL` 横向力和轴矩取虚拟自由到达与实际反弹到达的惯性动量和轴矩之差。两种滑移方法的壁面都随转子共转，单域使用运动反弹条件。

同一球壁转速下，可用 `si.spin=0 si.wall_spin=.001` 单独停掉网格旋转。独立壁速仅用于可变松弛时间的 D24 半格壁。省略时壁速跟随网格，旧日志仍按原约定读取。对照需保持网格、壁速、流速、探针和窗口一致，仅改变待考察的因素。

```sh
python3 -B -m Benchmarks.SlidingInterface.sphere_pressure \
    "$REF/run.log" "$SI10/run.log" "$CANDIDATE/run.log" > "$OUT/pressure.json"
```

依次提供单域旋转壁、原滤波方法和候选日志。固定网格候选另传 `--candidate-spin 0`。用单域选可辨频带，分别报告两个窗口的 18 项差异、跨窗新增峰和相对旧方法的结果。原方法间筛选保留在 `comparison_vs_baseline`。独立的单域对照要求所有可辨频带偏差不超过 0.5 dB 且没有连续两窗新增峰，未通过时仍写出 JSON 并返回 1。此项是研究目标，不能替代物理签收。

</details>
