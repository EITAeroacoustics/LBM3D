# SquareDuctScaling

128³ 单卡弱扩展示例。生产前处理写包，验证版求解器预热 10 步后计 20 步。仅保存日志，不写断点、探针或科学场。多卡配置由 T16 逐组留存。

复制整个目录到新的可写目录，进入该副本。以下命令使用一个 GPU，安装根目录由 EXAFLOW_ROOT 指定。

```sh
p="$EXAFLOW_ROOT/bin/exaflow_preprocess"
s="$EXAFLOW_ROOT/verification/bin/exaflow"
"$p" --check-config preprocess.inputs
"$p" --config preprocess.inputs
"$s" --check-config run.inputs
"$s" --config run.inputs
```

日志应包含 LBM_SINGLE_LEVEL_TIMING steps=20。 这些短程输入用于程序验证，物理结论需独立验收。

## 多卡重放

在双 NUMA、四卡 V100 工作站，2 卡使用 GPU 0 和 2，4 卡使用 0 到 3。复制对应规模、模式和卡数的输入对到新的工作目录。下例在该目录用系统 Open MPI 的 UCX PML 启动四卡，沿用工作站的正式通信选项。两卡时把 n 改为 2、placement 改为 ppr:1:numa，export LBM_GPU_MAP=0,2。其他站点按作业系统分配的设备与绑定规则调整。单卡按上节执行。

```bash
n=4
placement=ppr:2:numa
export OMP_NUM_THREADS=1 LBM_GPU_MAP=0,1,2,3
p="$EXAFLOW_ROOT/bin/exaflow_preprocess"
s="$EXAFLOW_ROOT/verification/bin/exaflow"
mpi=(mpirun --mca pml ucx --mca pml_ucx_tls any --mca btl ^uct --map-by "$placement" --bind-to numa -np "$n")
"${mpi[@]}" "$p" --check-config preprocess.inputs
"${mpi[@]}" "$p" --config preprocess.inputs
for mode in --check-config --config; do
    "${mpi[@]}" bash -ec '
        IFS=, read -ra devices <<< "$LBM_GPU_MAP"
        export CUDA_VISIBLE_DEVICES="${devices[OMPI_COMM_WORLD_LOCAL_RANK]}"
        exec "$@"
    ' rank "$s" "$mode" run.inputs || exit 1
done
```

单卡模板用于功能检查。正式计时请在统一验证入口指定 `--launch-config "$EXAFLOW_ROOT/verification/share/exaflow/benchmarks/SquareDuctScaling/workstation.json"`，保证单卡与多卡均使用 UCX。统计效率需按相同网格与分区设置做 1/2/4 卡三次交错重复，确认每次均正常退出且只有一个计时窗。以各卡数的单步时间中位数为 T₁、T₂、T₄。强扩展效率为 T₁/(N×Tₙ)，弱扩展为 T₁/Tₙ。不要将前处理、启动、读包或终态输出计入。
