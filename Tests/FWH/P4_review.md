# P4 静止固壁正式定版审查

2026-12-18，**P4 静止固壁候选通过复审，限定在 P4 清单范围内**。独立交付与验收依赖问题已关闭，见 [R5 复核](P4_R5.md)。保持生产功能冻结。以下保留首次定版审查的阻断结论、证据与当时的处置要求。

## 候选与结论依据

开发分支 `codex/exaflow-fw-h`，P3 基线 `8cfe1152`，审查前完整文件树 `db0c89957e8f8acc74267ecd088d2af147ede810`。共 46 个变动路径，13 个在 Source 下。此树含 P6 草稿，不可整树发布。工作站单独导出候选副本，移出 `Postprocess/FWH/acoustic.py`、`Tests/FWH/check_p6.py` 和 `Tests/FWH/P6.md`，以检验 P4 能否独立交接。共享文件仍需按内容分开。

本地 V100 工作站，最高四卡，Release，CUDA 70，FP32 分布，双精度重构，测试钩子关闭。首次 CPU 配置选到了不含并行 HDF5 的依赖，配置失败，改用统一 CPU EB 构建后成功。CPU 与 GPU 均用 Runtime 安装组件，安装后预处理器 SHA256 为 `13ccc2a2e4ab208d9655e5f3833bf9c8a912922c96e944aa49974b917cb3ab22`，求解器为 `1eb69b334beff918eb26b11a0ea2d645a105d6b3ff6a0c4bc11d2f10e5c4df65`。不以本轮新二进制替代历史计时基线。

## 首次审查的交付问题（已由 R5 关闭）

1. **P4 主验收依赖未交付的 P6。** 在上述副本执行 `python3 -B Tests/FWH/check_p4.py --preprocess <pre> --solver <solver>`，2624 片单体完成后，行 136–145 无条件调用声学程序，退出 1，报 `No module named Postprocess.FWH.acoustic`。因此第二档单体和双体检查也无法执行。`Tools/plan_regression.py:59` 用 && 串联，失败还会截断混合面和 R2。将声学零扰动断言迁至单独的 P4+P6 联调目标，保留原判据，禁止缺模块静默跳过。
2. **候选清单无法单独自检。** 完整树 45 项规则检查通过。独立副本执行 `python3 -B -m unittest discover -s Tests/Reviews -p test_plan_regression.py` 退出 1，`test_inventory_and_rules` 对上述三个 P6 文件各失败一次。拆分选测表、关联断言、README 和阶段台账中需要 P6 文件的部分。保留后续阶段规划与真实依赖。不得通过打包未验收的声学代码消除失败。
3. **交付范围未闭合。** Runtime 安装目录包含求解器、前处理器和常规样例，未找到含 `surface_sampling.` 的输入及说明，也未带独立回放和修复工具。当前接口说明位于源码树 [SurfaceSampling.md](../../Source/SurfaceSampling.md)，第 285 行的 P3 历史表述需要明确适用范围。建议沿用独立配套包，列明工具、依赖、输入增量与迁移提示，使用实际交付清单在空目录验收。无需将 Python 计算引入求解器。

## 复测与复用台账

除已标明的失败和范围外，下表实测项退出码为 0。复现入口在 [回归索引](README.md)及各阶段记录。所有生产运行使用上述安装版本。测试副本仅替换采样编译单元，重新设备链接，未向生产构建加入制造场。

| 范围 | 证据和判定 |
|---|---|
| [R0](P4_R0.md) 与 [R1](P4_R1.md) | 旧缺陷仅保留历史复现记录。本次 `check_p4_r0.py --dual` 严格通过。薄板、厚板、宽槽及近邻实体本侧受影响数均为零，槽底峰值 2.22e−13，窄槽预检和重叠实体拒绝，NaN 未发布。`check_p4_affine.sh` 误差 1.102e−17，共面支撑拒绝。 |
| [R2](P4_R2.md) | 无 P6 副本执行 `check_p4_r2.py`。核对 32/16 分块与源身份、空所有者、1/2/4 卡及 2→4 卡续算、旧尾排除和修复。ParaView 两读者各 5 帧 × 3 面。重复身份、法向、质心、压力、平移五项拒绝，模拟旧布局限读取。 |
| 跨批次续算 | 从安装目录 Assembly 模板取两倍切割，沿用 R2 两壁及 (2,2,2) 至 (30,30,30) 间距 4 的盒，间隔 1，双卡连续 18 步，第 11 步存断点，单卡新目录恢复至 18 步。`check_p4_r2.compare` 对照段首 [0,11]，整段三面几何、时刻和字段一致，父 H5 摘要不变。覆盖 8 帧满批及短批，不作超长历史容量证明。 |
| [R3](P4_R3.md) | 复算原始双卡两轮的 `sample_max` 均值，单体、双体、混合面分别下降 22.16%、45.02%、41.81%。只对应采样阶段。历史四卡每实体重构负载最大值与均值比 1.98、1.85，行数均衡，单体刷新与关闭最高 558.04 ms。当前轻量规模优先双卡，保留长尾跟踪。 |
| [R4](P4_R4.md) | 同一生产源码复用 T67、T73、T78～T80 与三档实测，未重复全矩阵。读取 [原始记录](P4_R4.json)，按 `CASES` 调用 `acceptance`，含 STL 摘要的结果与原记录相等。制造场阶 1.966、2.389，独立几何复算 76552 片，480 点非零流速误差最大 2.811e−16。保留 T78 摘要变更依据。两步压力与 IBM 粗步动量交换仅作对照，真实阻力网格无关性未验收。 |
| P3、P5、P6 | 无 P6 副本通过 `check_p3_archive.py` 双盒 1→2→1、两读者、空前缀、保护与负例。`check_p2c.py` 和 `check_p2d.py` 通过。P5 真实转子与滑移通量不在范围，P6 的声学精度也不随 P4 放行。 |
| 结构复核 | 完整树 `plan_regression.py --release` 用于盘点，未将生成计划视作执行；格式检查覆盖 13 个 C++ 和 16 个 Python 文件，模块边界、差异空白检查通过。整项目物理、长窗和集群强扩展不在本次模块定版范围。 |

## 代码复核与后续顺序

`RunPlan.cpp:400–409` 在配置检查返回前装配。`SurfacePlan.cpp:158–235` 处理实体身份和归属，`SurfelSampler.cpp` 共享流体侧可见性，`CentroidFit.H` 做二次正交化、秩及残差检查，失效支撑在提交前协调退出。`SolidSurface.H` 的分布式格索引排序保留 64 位子格号，避免集中全部面片。每面仍有 INT_MAX/50 总片数限制，逐面执行集体重排，设备静态表预算不限制全部临时工作区。无需依据本轮小算例更改路由。

输入异常复核在临时双体副本反转一个三角形的绕序。块索引和案例 Manifest 分别拦截了两次不一致，均在预检拒绝。该结果只证明封装完整性保护。`FacetCentroid` 要求投影非零，回放另要求正向绕序，不能据此推断生产者已对任意自洽错误几何做独立判别。未发现正常预处理样例产生负投影。

本轮同一安装程序在完整开发树运行 `check_p4.py` 通过，移除 P6 后的 `check_p4_mixed.py` 也通过。无 P6 副本以 `check_p4_r3.py --ranks 2 --repeat 1 --reference Tests/FWH/P4_R3.json` 补齐程序路径后复测。关闭、单体、双体和混合四组逻辑摘要对照通过，后三组 8 帧累计采样最大值依次为 8.70、12.09、13.54 ms。单轮只核对正确性及开销量级。

建议按以下顺序复审。

1. 保持生产代码冻结，拆分独立固壁验收与声学联调，按 P3 基线生成只含 P4 的文件及共享段落清单。
2. 从清单导出至空目录，复跑选测自检、P4 主验收、混合面及 R2，核对安装模板、读者、修复和父档。保留完整开发树的 P4+P6 对照。
3. 复核实际提交差异及交付摘要，清除所有未关闭的独立交付失败后再决定标签与集成。临时构建、试验包、快照及日志只在本轮专属目录保留至证据核对结束。

---

# P4 静止固壁采样工程收口审查

2026-12-18。结论为保留开发候选，暂缓正式定版。审查对象是 `codex/exaflow-fw-h` 的本地工作区，基线 `8cfe1152`，审查前树 `232b40f95f9c7f3990b85047efc37e4b03a55ea8`，工作站清单 1243 项匹配。P3 发布标签不含这批变更。此次只追加评审记录。

## 先分清已经实现的功能

| 层次 | 实现和边界 |
|---|---|
| 已提交 | `Source/Solver/MultiRegionDriver.H:12–49` 有独立区域同步步进、共同时间、姿态和壁速，`Tests/PackageConsumer/regions.cpp` 测试角度和时钟。驱动明确不交换滑移通量。 |
| 已提交 | P2 双桨人工面、异速反转、初相位、惯性系还原与独立回放。此次复跑 `python3 Tests/FWH/check_p2d.py` 通过。历史旋转球与滑移界面也有独立试验。 |
| 工作区 | P4 支持静止单体、具名多体及与包络盒混合采样。P6 有固定面时频域计算。 |
| 未找到生产接入证据 | `Source/Output/SurfaceSeries.cpp:154–170,326` 只写 fixed。`Postprocess/FWH/acoustic.py:129–130` 拒绝旋转源。独立时钟测试不能证明跨域守恒推进。P5 仍需零转速通量验收、真实单桨与异速双桨同步归档、在线与回放姿态对照。 |

## 放行前必须解决

1. **薄壁背侧数据进入流体侧拟合。** `SurfelSampler.cpp:164–204` 按包围盒枚举格心，`CentroidFit.H:17–47` 按密度有限性取点，缺少与当前面元的流体侧连通性判断。这违反 `Source/SurfaceSampling.md` 第 97 行的隔壁误采检查。下述单卡测试直接调用本候选 GPU 函数。令格距 1，固体占 x∈[2.05,2.85]，本侧 x>2.85 为静止参考态，背侧速度 0.03、密度 1.003，屏蔽切割格 i=2。仅保留本侧时速度和压力扰动均为 0。开放背侧完整格心后，速度 0.01134047，压力扰动 0.000378016，约为背侧设定跳变的 37.8%。这是构造的局部模板反例，不能外推为真实桨叶声压误差。即使同一时刻与原生质心输出逐位一致，共用的重构也会同时受影响。
2. **几何缺失与流场失效共用 NaN。** `SurfelSampler.cpp:70–113` 将无效区域写成 NaN，核函数也跳过物理密度非有限的格点。测试中一个本侧有效点被注入 NaN 后仍输出正常值。应以静态支撑表明确排除无效格，入选样本非有限或非正即协调失败，报告实体、面元、步、格心及进程。核函数级反例未验证整个求解器其他保护是否提前拦截。
3. **预检没有完成支撑验收。** `RunPlan.cpp:400–413` 配置检查提前返回，`SolidSurface.H:147–155` 在初始化才建请求，秩不足在采样时才暴露。把几何可见性、非共面性、秩和条件数检查前移，拒绝不可用模板，避免运行中局部断言。增加尺寸、法向单位性、重复 subcell_id、归属唯一性和全局数量核对。对坏包在 MPI 集体阶段开始前协调拒绝，并验证无新发布物、父档不变。
4. **归档语义和文档不完全一致。** `SolidSurface.H:60–76` 实际按 box_id 再按全局 subcell_id 排序，协议第 129 行规定按实体、surfel_cell、subcell_id。更换 MPI 映射与更换网格分块是两种情况。现有续算证明了前者的一组情况。明确固定分块约束或落实与分块无关的点序，改变既有排序时更新排序版本。第 73 行要求具名装配显式引用 body，`SurfacePlan.cpp:102–112` 在具名单体缺省时自动绑定，重复绑定只报实体名。统一规则并列出冲突的两个面名。
5. **独立回放未校核状态关系。** `replay.py:373–380,491–506` 校验正密度和声明的摘要，未逐行复算压力。以 `write_p2b.write_pair` 生成样例，将 `/Surfaces/wall/Fields/00000000/pressure_fluctuation[0]` 加 1，仍读完四帧，标记 structure-only。这仅证明无摘要的 V1 语义缺口。P4 已封存文件的单字段改写另有摘要保护。建议用归档参考密度与换算系数校核，明确容差，检查两个读取路径和修复路径，不允许为错误内容重新发布。

## 并行效率

生产代码已预建归档行划分与路由。每个实体每个采样时刻仍分别分配四分量临时场、遍历相关整块、上传剔除列表、填充邻区、逐块上传质心请求、回传和同步，之后用主机缓冲重排。见 `SurfelSampler.cpp:65–114,213–251,285–302` 和 `SolidSurface.H:150–161`。全局均分归档行无法保证几何所有者计算均衡。单面元帧载荷 40 B，路由四个 double 共 32 B，实际跨进程传输仅计非本地行。多体启动时重复扫描全部几何并复制面片。当前 `INT_MAX/48` 限制约 4474 万面元每面，属于实现上限。

工作站单节点 CPU 微测抽取原 `Exchange`，共 16384 行，每次 512 KiB 逻辑载荷。预热 3 组，随后 20 组，每组 10 次，取各进程组均耗时的最大值，再取中位数。包含结果分配和 MPI 传输，不含采样、发送打包、行重排及 HDF5。单进程三模式等价，波动提示不能把不同列直接换算成加速比。

| MPI 进程 | 全部本地 μs | 均匀交换 μs | 单一供数进程 μs |
|---|---:|---:|---:|
|1|95.38|87.77|75.99|
|2|58.09|78.15|85.24|
|4|30.20|65.25|91.20|

四进程单一供数约为本地路由耗时的 3 倍。优先量测各进程重构量、远程行数、等待和设备同步。该结果不构成端到端 GPU 强扩展证据。

## 验收证据与实施顺序

既有[开发回归](P4.md)覆盖单体与双体逐面密度、闭合、常压合力与力矩、两档几何细分、仿射核、双体 2→1 恢复、混合前缀修复及原生 T67、T73。此次复核清单、模块边界、样式、双桨回放及下列增量测试。未重复全量构建、T67、T73 或四卡求解。原生 T67 的 1/2/4 卡结果仅对原生密度负责。

| 顺序 | 工作及退出条件 |
|---|---|
| P4-R0 | 固化薄壁、窄缝、曲面、近邻双体、坏包和有效格 NaN 反例。用真实 EB2 案例确认可实现的几何范围。分别给出常量、线性、跨壁跳变的独立真值。 |
| P4-R1 | 与核心共用基于面侧、局部可见性和流体连通性的静态模板。单靠法向半空间不能处理凹面。隔壁扰动不得影响本侧，支撑不足须预检定位。非退化 FP64 仿射核最大误差建议 ≤1e-12，生产 FP32 输入按量化误差另定。重跑 T67、T73，协调核心公共输出相关选测。 |
| P4-R2 | 冻结点序与实体契约，加入预检摘要、独立状态关系及坏档回归。双体、混合面做 1/2/4 分区、空所有者、断点在非采样步、旧尾排除、独立修复和 ParaView 实读。逐帧按面元对应检查五个量。 |
| P4-R3 | 固定几何先测关闭、单体、双体和混合面的增量开销。记录最大与平均负载、显存与主存峰值、GPU 重构、传输、MPI、写盘和封卷。根据占比依次考虑多体共享支撑场、常驻请求、合并 GPU 任务、复用收发区和全局无远程行的快速路径。优化后逐位对照。 |
| P4-R4 | 固定 STL 和物理位置，独立改变流场网格间距与切割细分，至少三档，另外输出真实流动下压力积分与 IBM 载荷，不要求二者相等。补足独立质心及法向重算、非零速度端到端对照、回归选测和交付清单后再审。P5 属于独立放行条件。 |

## 复现附录

以下片段是审查探针，不属于生产构建。保存为 cut.cu，用候选 AMReX CUDA 头、项目 Source/Sampling 和 Source/Case、MPI 头，nvcc C++20、AMREX_SPACEDIM=3、扩展 lambda 与 relaxed constexpr 编译。模式 0 是单侧，1 是双侧，2 是单侧有效支撑中有一个 NaN。

```cpp
#include <CentroidFit.H>
#include <cuda_runtime.h>
#include <cstdio>
__global__ void probe(double* result) {
 int mode=threadIdx.x;
 amrex::Real field[4*150];
 amrex::Array4<amrex::Real> a(field,{0,0,0},{6,5,5},4);
 for(int k=0;k<5;k++)for(int j=0;j<5;j++)for(int i=0;i<6;i++){
   bool hide=i==2 || (mode!=1 && i<2) || (mode==2 && i==4 && j==2 && k==2);
   a(i,j,k,0)=hide?NAN:(i<2?1.003:1.);
   a(i,j,k,1)=i<2?0.03:0.;
   a(i,j,k,2)=0.;a(i,j,k,3)=0.;
 }
 lbm3d::CentroidRequest q{{2.85,2.5,2.5},{0,0,0},{4,4,4}};
 lbm3d::ReconstructCentroid<4>(result+4*mode,q,a,{0.,0.,0.},{1.,1.,1.},{0,0,0});
}
int main(){
 double* r;
 if(cudaMallocManaged(&r,12*sizeof(double))!=cudaSuccess)return 1;
 probe<<<1,3>>>(r);
 if(cudaDeviceSynchronize()!=cudaSuccess)return 2;
 for(int i=0;i<3;i++)printf("mode %d rho=%.16g ux=%.16g p=%.16g\n",i,r[i*4],r[i*4+1],(r[i*4]-1)/3);
 cudaFree(r);
}
```

MPI 微测用下列代码，`mpicxx -O2 -std=c++20` 编译，`mpirun --bind-to core -np N` 运行。用 MPI_COMM_WORLD 代替项目通信器，保留原交换逻辑。

```cpp
#include <mpi.h>
#include <algorithm>
#include <numeric>
#include <vector>
#include <cstdint>
#include <climits>
#include <cassert>
#include <cstdio>
#define AMREX_ALWAYS_ASSERT assert
#define BL_MPI_REQUIRE(x) assert((x)==MPI_SUCCESS)
namespace pd {MPI_Comm Communicator(){return MPI_COMM_WORLD;}}
using I = std::int64_t;
struct Exchange {
  std::vector<int> send, recv, from, to;
  explicit Exchange(std::vector<int> counts)
      : send(std::move(counts)), recv(send.size()), from(send.size()),
        to(send.size()) {
    BL_MPI_REQUIRE(MPI_Alltoall(send.data(), 1, MPI_INT, recv.data(), 1,
                                MPI_INT, pd::Communicator()));
    auto prefix = [](auto const& n, auto& starts) {
      AMREX_ALWAYS_ASSERT(std::accumulate(n.begin(), n.end(), I(0)) <= INT_MAX);
      std::exclusive_scan(n.begin(), n.end(), starts.begin(), 0);
    };
    prefix(send, from);
    prefix(recv, to);
  }
  std::vector<double> Transfer(std::vector<double> const& data) const {
    std::vector<double> result(to.back() + recv.back());
    BL_MPI_REQUIRE(MPI_Alltoallv(data.data(), send.data(), from.data(),
                                 MPI_DOUBLE, result.data(), recv.data(),
                                 to.data(), MPI_DOUBLE, pd::Communicator()));
    return result;
  }
};
int main(int argc,char** argv){
 MPI_Init(&argc,&argv);int r,p;MPI_Comm_rank(MPI_COMM_WORLD,&r);MPI_Comm_size(MPI_COMM_WORLD,&p);
 for(int mode=0;mode<3;mode++){
  int n=16384;std::vector<int> sizes(p);
  for(int i=0;i<p;i++)sizes[i]=mode==0?(i==r?4*n/p:0):mode==1?4*n/(p*p):(r==0?4*n/p:0);
  Exchange route(sizes);std::vector<double> data(std::accumulate(sizes.begin(),sizes.end(),0),1.);
  std::vector<double> times;
  for(int k=0;k<23;k++){
   MPI_Barrier(MPI_COMM_WORLD);auto t=MPI_Wtime();
   for(int j=0;j<10;j++){auto a=route.Transfer(data);assert(a.size()==4*n/p&&a.back()==1);}
   double time=(MPI_Wtime()-t)*1.e5,slow;
   MPI_Reduce(&time,&slow,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
   if(r==0&&k>=3)times.push_back(slow);
  }
  if(!r){std::sort(times.begin(),times.end());printf("ranks %d mode %d median_us %.3f\n",p,mode,(times[9]+times[10])/2);}
 }
 MPI_Finalize();
}
```
