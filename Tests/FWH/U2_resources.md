# U2 自动资源管理与观测点输入

本地工作站 Release，FP32 分布函数存储，生产测试钩子关闭。CPU 前处理与后处理使用 hf/unified/amcpu，CUDA 求解使用 hf/deps/amrex。最多使用两张卡。见[输入及示例](../../Examples/FWH/README.md)和[候选清单](U2_candidate.sha256)。

## 使用约定

- lbm3d_post 的 --config、--check-config、--verify 均要求 observer.file。CSV 表头为 id,x,y,z，至少一个点，编号唯一，坐标有限。已取消内联坐标。整组校验检查点表格式，仍覆盖所有授权面。计算与计算预检另检查所选面的外部位置。
- 默认每进程所有采样组锁页写缓存合计以 64 MiB 为软目标。填写 fwh.max_buffer_mib_per_rank 后执行硬上限。先为显式批长和每个活跃自动组的首帧预留，再按各进程实际行数二分求共同可行批长，自动最多 32 帧。启动时归约约束，无需收集各进程的面元表。预算不包含其他内存。
- 自动卷长按 1 GiB 除以含填充及时间轴的单帧字节数向下取整，限制在 1 至 65536 帧。文件元数据另计。每组 batch_frames、frames_per_file 可分别显式指定。采样时间和断点边界优先。

## 验证记录

check_auto_buffers.py 使用 32³ TGV，两个组分别为 4704 和 2904 行。双进程各持有 2352 和 1540 行、2352 和 1364 行。以下为写缓存有效载荷，不代表进程 RSS。

|进程数|每进程上限|两组驻留帧数|最大字节数|
|---|---|---|---|
|1|1 MiB|4、4|973824|
|2|1 MiB|8、8|996352|
|2|1 MiB，首组指定 8|8、9|1045632|
|2|默认软目标|32、32|3985408|
|2|短窗口，第二组未启动|3、0|225792|

16 帧非均匀场按面元编号排序后，自动双卡与显式单卡逐位一致。通过单卡到双卡续算及归档回读。100001 帧仅执行预检，核对卷长和卷数。未实际写满 1 GiB。

示例 acoustic.inputs 单卡 3584 行共 109 帧，自动批长 32、卷长 9360，写 1 卷 4 批。指定批长 8、卷长 64，写 2 卷 14 批。逐帧时间和采样数据一致。双进程后处理读取同一 CSV，near、far 按 downstream、side 顺序分别得到 77、76、64、74 个时域样本，每条频谱 7 个频格。两类输出均核对 observer_id。批次数不代表吞吐提升，未验证多节点性能。

复测时使用独立空目录，按工作站实际分配指定 LBM_GPU_MAP 和 CUDA_VISIBLE_DEVICES。以下从源码根目录执行，BIN 指向包含三个程序的 bin 目录，Python 环境需含 h5py、NumPy 及项目 Tools。

```bash
args=(--preprocess "$BIN/lbm3d_preprocess" --solver "$BIN/lbm3d" --post "$BIN/lbm3d_post")
python3 Tests/FWH/check_auto_buffers.py "${args[@]}"
python3 Tests/FWH/check_controls.py "${args[@]}" --empty-rank
python3 Tests/FWH/check_integrity.py "${args[@]}"
python3 Tests/FWH/check_versions.py --post "$BIN/lbm3d_post"
python3 Tests/FWH/check_post_resources.py "$(dirname "$BIN")"
python3 Tests/FWH/check_storage.py "$BIN/lbm3d_preprocess" "$BIN/lbm3d" --ranks 2
```

上述测试通过，覆盖空进程、双采样时钟、部分卷、容量预检、归档损坏、历史归档、点表错误及后处理资源限制。未开展新的工程分辨率预检或物理验收。
