#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 0 ]]; then
    printf 'Usage: %s\n' "$0" >&2
    exit 2
fi

bundle_dir=$(cd "$(dirname "$0")" && pwd)
cd "$bundle_dir"
sha256sum -c SHA256SUMS
mkdir -p work
tar -xzf project.tar.gz -C work
tar -xzf ilbmrex-upstream.tar.gz -C work
tar -xzf amrex-26.11-source.tar.gz -C work
tar -xzf cmake-3.30.9-linux-x86_64.tar.gz -C work

work_dir=$bundle_dir/work
cmake_bin=$work_dir/cmake-3.30.9-linux-x86_64/bin/cmake
amrex_src=$work_dir/lbm3d-amrex-26.11
project_src=$work_dir/LBM3D
cuda_compiler=${CMAKE_CUDA_COMPILER:-/usr/local/cuda/bin/nvcc}
cuda_arch=${LBM_CUDA_ARCH:-70}
{
    "$cuda_compiler" --version
    mpirun --version
    c++ --version
    python3 --version
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
} > "$work_dir/toolchain.txt" 2>&1

"$cmake_bin" -S "$amrex_src" -B "$work_dir/amrex-build-3d" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$cuda_compiler" \
    -DCMAKE_CUDA_ARCHITECTURES="$cuda_arch" \
    -DCMAKE_INSTALL_PREFIX="$work_dir/amrex-install-3d" \
    -DAMReX_SPACEDIM=3 -DAMReX_GPU_BACKEND=CUDA \
    -DAMReX_PRECISION=DOUBLE -DAMReX_MPI=ON -DAMReX_PARTICLES=ON \
    -DAMReX_FORTRAN=OFF -DAMReX_CUDA_FASTMATH=OFF \
    > "$work_dir/amrex-config-3d.log" 2>&1
"$cmake_bin" --build "$work_dir/amrex-build-3d" --parallel 4 \
    > "$work_dir/amrex-build-3d.log" 2>&1
"$cmake_bin" --install "$work_dir/amrex-build-3d" \
    > "$work_dir/amrex-install-3d.log" 2>&1
"$cmake_bin" -S "$project_src" -B "$work_dir/lbm3d-build" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$cuda_compiler" \
    -DCMAKE_PREFIX_PATH="$work_dir/amrex-install-3d" \
    > "$work_dir/lbm3d-config-3d.log" 2>&1
"$cmake_bin" --build "$work_dir/lbm3d-build" --parallel 4 \
    > "$work_dir/lbm3d-build.log" 2>&1

mkdir -p "$work_dir/smoke"
cd "$work_dir/smoke"
CUDA_VISIBLE_DEVICES=0 "$work_dir/lbm3d-build/lbm3d" \
    "$project_src/Benchmarks/TGV3D/inputs_physics_64" max_step=2 \
    > "$work_dir/smoke.log" 2>&1
grep 'LBM STEP 2 ends' "$work_dir/smoke.log"
grep 'finalized' "$work_dir/smoke.log"
