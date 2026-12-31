#!/usr/bin/env bash
# Assemble a Linux release candidate from three builds of the same source tree.
set -euo pipefail
if [[ $# != 4 && $# != 5 ]]; then
    echo "Usage: $0 CPU_BUILD CUDA_BUILD HOOKS_BUILD NEW_OUTPUT_DIR [T16_RESULTS_DIR]" >&2
    exit 2
fi
cpu=$(realpath "$1")
gpu=$(realpath "$2")
hooks=$(realpath "$3")
python3 -B "$(dirname "$0")/runtime_candidate.py" install "$cpu" "$gpu" "$hooks" "$4"
output=$(realpath "$4")
root=$output/exaflow
for name in Assembly UniformFlow WallComparison ChannelWMLES TGV3D SquareDuct FixedSTL NonconvexSTL RefinedSphere3D RefinedTGV; do
    for file in preprocess.inputs run.inputs; do
        test -s "$root/share/exaflow/$name/$file"
    done
done
test -s "$root/share/exaflow/Assembly/lower.stl"
test -s "$root/share/exaflow/Assembly/upper.stl"
test -s "$root/share/exaflow/UniformFlow/restart.inputs"
test -s "$root/share/exaflow/FixedSTL/external.inputs"
if [[ $# == 5 ]]; then
    for grid in 128 256 512; do
        for mode in strong weak; do
            for ranks in 1 2 4; do
                pair="scale$grid/$mode/inputs-${ranks}gpu"
                target="$root/verification/share/exaflow/replay/$pair"
                mkdir -p "$target"
                cp "$5/$pair/preprocess.inputs" "$5/$pair/run.inputs" "$target"
            done
        done
    done
fi
cd "$root"
test -s verification/bin/exaflow_verify.py
for private in verification/share/exaflow/benchmarks/TGV3D/inputs_smoke_64 \
               {bin,verification/bin}/lbm3d_{preprocess,solver}_contract; do
    if [[ -e "$private" || -L "$private" ]]; then
        echo "Unexpected internal test input or executable: $private" >&2
        exit 1
    fi
done
for file in TGV3D/{mpio.py,rank_gpu.py,mpi_log.py,plane_hdf5.py,compare_field_summary.py,T08_gpu_smoke.py} \
            SquareDuct/T14_square_duct.py SquareDuctScaling/{T16_square_duct_scaling.py,grids.json,workstation.json,compare_scaling.py}; do
    test -s "verification/share/exaflow/benchmarks/$file"
done
{
    uname -sm
    for build in "$cpu" "$gpu" "$hooks"; do
        grep -E '^(CMAKE_CUDA_ARCHITECTURES|CMAKE_BUILD_TYPE|LBM_[A-Z0-9_]+):' "$build/CMakeCache.txt"
    done
    for program in bin/exaflow_preprocess bin/exaflow_fwh_pack bin/exaflow bin/lbm3d_layout verification/bin/exaflow verification/bin/lbm3d_compare_state; do
        test -x "$program"
        echo "$program"
        ldd "$program" | sed -E 's/ \(0x[[:xdigit:]]+\)//g'
    done
} >runtime.txt
if grep -F 'not found' runtime.txt; then exit 1; fi
cat >README.md <<'README'
# exaflow Linux x86_64

解压到新目录，进入 exaflow/，运行 `sha256sum -c SHA256SUMS`，检查 runtime.txt 中的设备架构和动态库。
先加载配套的 Open MPI 5.0.11 与 UCX，确认 mpirun 和 libmpi 来自同一安装前缀。运行包不包含 MPI。
设置 `export EXAFLOW_ROOT="$PWD"`，再运行 `export PATH="$EXAFLOW_ROOT/bin:$PATH"`。
请先读 [使用手册](share/exaflow/README.md)，复制整套模板到可写目录后操作。
归档只使用同步 MPIO。旧分片文件请保留原件，使用原版本读取。FW-H 修复需要同包的 exaflow_fwh_pack。
普通案例使用 exaflow_preprocess 和 exaflow。lbm3d_layout 仅供离线球体研究脚本调用。只有 [T16](verification/share/exaflow/SquareDuctScaling/README.md) 使用 verification/bin/exaflow。
在分配的四卡主机上，使用已安装 NumPy 和 h5py 的 Python 3.10+ 环境执行 `python3 verification/bin/exaflow_verify.py check-01`。详见[安装后验证](share/exaflow/README.md#安装后验证)。
如附带 verification/share/exaflow/replay，每个 scale*/模式/inputs-*gpu 子目录含与卡数对应的两份输入。
README
find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum >SHA256SUMS
sha256sum --quiet -c SHA256SUMS
cd "$output"
tar czf exaflow-linux-x86_64.tar.gz exaflow
sha256sum exaflow-linux-x86_64.tar.gz >exaflow-linux-x86_64.tar.gz.sha256
