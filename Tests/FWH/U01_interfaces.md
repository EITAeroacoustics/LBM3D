# FW-H U0、U1 输入与预检验证

2026-12-17 · [审查基线](Input_review.md) · [候选清单](U01_candidate.sha256) · [用户示例](../../Examples/FWH/README.md)

## 接口边界

- U0 在参考状态确定后、创建目录前拒绝非正密度、非有限值和速度模达到或超过声速的输入。归档读取也执行该判据，单独定位声学参考量与时钟错误。既有不合规归档仍可保留追溯，但两个读者都不会将其标为可用。未修改归档。
- 整组校验使用已有每进程内存预算。在读取大块几何前检查规模，在样本读取前估算局部几何、重排与批缓存增长，按最忙进程报告。时间轴在各卷读取前另按本地行数与保留缓存检查。校验跳过观测点积分及结果输出。估算不包括 MPI、HDF5、分配器等全部开销，不等于 RSS 硬限制。
- 当本段确定新增零帧时，报告组、历史帧数和下一起点，保留合法空段。未改变采样时钟、批长、卷长及段授权规则。
- U1 省略 start_l0_step 等价于 0。单组归档可以省略 input.group，多组须显式选择。省略 eitfwh.domain 时由 bins 推断，否则默认时域。日志 group_source 和 domain_source 显示来源，验证模式积分域不适用。不引入工程分辨率预检。

## 轻量验证

本地 GPU 工作站，CUDA 设备 2、3，单机 1～2 MPI 进程，OMP 2。使用独立的 Release CPU 和 CUDA 干净构建目录，FP32 分布存储开启，测试钩子关闭，AMReX 路径后缀分别为 hf/unified/amcpu、hf/deps/amrex。ROOT/bin 指向本轮构建产物。在仓库根目录逐条执行。

```bash
export CUDA_VISIBLE_DEVICES=2,3 LBM_GPU_MAP=2,3 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
args=(--preprocess "$ROOT/bin/lbm3d_preprocess" --solver "$ROOT/bin/lbm3d" --post "$ROOT/bin/lbm3d_post")
python3 Tests/FWH/check_controls.py "${args[@]}" --empty-rank
python3 Tests/FWH/check_post_resources.py "$ROOT"
python3 Tests/FWH/check_integrity.py "${args[@]}"
```

- [采样和控制](check_controls.py)单独复跑通过。L0/L1 省略起点与显式 0 的计划一致，分别输出 13 和 8 帧。验证零帧提示、声速上下边界、错误配置无发布、空分区、多组歧义、奇偶帧频格、显式和推导频域逐字节一致。
- [资源与观测点](check_post_resources.py)通过。整组验证在 1 MiB 几何预算及 2 MiB、48 帧批预算下按预期拒绝，在 32 MiB 下通过。仅选择一面且输入内部点的验证任务仍检查全部四面，不分配接收缓存，不产生结果文件。
- [双读者及续算](check_integrity.py)通过。1→2 rank 续算，授权父段前缀，末段自动选组，参考速度 (0.4,0.4,0.4) 及声速边界双读者拒绝，破坏摘要、行序、时间轴、历史关系等均被检测。
- 另用 16³、2 步开放边界验证继承参考速度 (0.02,0,0)，Python 完整校验 3 帧。使用简化后的 preprocess、acoustic、post、frequency 示例分别执行预检和正式运行，109 帧，时域和频域各面各点所有数据集与原显式后处理配置逐字节相同。原说明的有效窗均少写 1 帧，按 109−4−ceil(传播时延跨度/0.25) 复核后改为 near 77、76 帧，far 64、74 帧。频格为 0～6。
- 测试过程记录。首次奇数帧非法频格用例复用已有结果文件名，被输出保护提前拒绝。将负例移到发布前。一次控制回归与示例共用 GPU 3，AMReX 初始化请求 24,375 MiB 时仅余 7,467 MiB，导致分配失败。结束重叠任务后单独复跑，不修改求解器分配逻辑。
- 未执行旧 V2 可执行文件迁移、全项目回归、集群性能及工程物理验收。U2 自动批长和分卷、U3 授权配置继承仍待实施。
