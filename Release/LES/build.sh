#!/usr/bin/env bash
# Usage: build.sh NEW_BUILD_DIR NEW_INSTALL_PREFIX
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${GPU_AMREX:?set GPU_AMREX to the CUDA AMReX cmake directory}"
: "${CPU_AMREX:?set CPU_AMREX to the CPU AMReX cmake directory}"
: "${HDF5_DIR:?set HDF5_DIR to the parallel HDF5 cmake directory}"
build=${1:?absolute build directory}
prefix=${2:?absolute install prefix}
[[ "$build" == /* && "$prefix" == /* && ! -e "$build" && ! -e "$prefix" ]] ||
    { echo "Use new absolute paths for build and install" >&2; exit 2; }
common=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="${CXX:-/usr/bin/c++}"
    -DHDF5_DIR="$HDF5_DIR" -DLBM_DISTRIBUTION_FP32=ON -DLBM_ENABLE_TEST_HOOKS=OFF)
cmake -S . -B "$build/gpu" "${common[@]}" -DAMReX_DIR="$GPU_AMREX" \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH:-70}" -DLBM_PREPROCESS_ONLY=OFF
cmake -S . -B "$build/cpu" "${common[@]}" -DAMReX_DIR="$CPU_AMREX" \
    -DLBM_PREPROCESS_ONLY=ON -DLBM_BUILD_BENCHMARK_CASES=ON
cmake --build "$build/gpu" --target exaflow -j "${JOBS:-6}"
cmake --build "$build/cpu" --target exaflow_preprocess -j "${JOBS:-6}"
bash Release/LES/install.sh "$build" "$prefix"
