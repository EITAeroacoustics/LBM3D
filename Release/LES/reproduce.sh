#!/usr/bin/env bash
# Usage: reproduce.sh {build|installed} DEPS WORK_OR_INSTALL [PREVIOUS_INSTALL]
set -euo pipefail
if [[ $# -lt 3 || $# -gt 4 || ( $1 != build && $1 != installed ) ]]; then
    echo "Usage: $0 {build|installed} DEPS WORK_OR_INSTALL [PREVIOUS_INSTALL]" >&2
    exit 2
fi
mode=$1
deps=$(realpath -- "$2")
target=$(realpath -m -- "$3")
peer=
if [[ $# == 4 ]]; then
    peer=$(realpath -- "$4")
fi
cd "$(dirname "$0")/../.."
release=$PWD/Release/LES
sha256sum --quiet -c "$release/frozen.sha256"
(cd "$deps" && sha256sum --quiet -c SHA256SUMS && sha256sum --quiet -c "$release/dependencies.sha256")
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$deps/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0,1}"
python3 -B -c 'import h5py, numpy; print("NumPy", numpy.__version__, "h5py", h5py.__version__)'
if [[ $mode == build ]]; then
    export GPU_AMREX="$deps/deps/amrex/lib/cmake/AMReX"
    export CPU_AMREX="$deps/unified/amcpu/lib/cmake/AMReX"
    export HDF5_ROOT="$deps/deps/hdf5" HDF5_DIR="$deps/deps/hdf5/cmake"
    mkdir -- "$target"
    bash "$release/build.sh" "$target/build" "$target/install"
    target="$target/install"
else
    cmp "$release/runtime.sha256" "$target/SHA256SUMS"
fi
(cd "$target" && sha256sum --quiet -c SHA256SUMS)
for item in VERSION expected.json check.py; do
    cmp "$release/$item" "$target/$item"
done
args=()
if [[ -n "$peer" ]]; then
    (cd "$peer" && sha256sum --quiet -c SHA256SUMS)
    if [[ $(cat "$peer/VERSION") != exaflow-les-baseline-20261218 ]]; then
        echo "Expected the previous frozen LES installation (20261218)" >&2
        exit 2
    fi
    args=(--cross "$peer/bin")
fi
bash "$release/review.sh"
python3 -B "$target/check.py" "$target/bin" "${args[@]}"
if [[ -n "$peer" ]]; then
    python3 -B -m Tests.Reviews.les_cleanup_20261218.cross_stl "$peer" "$target"
fi
