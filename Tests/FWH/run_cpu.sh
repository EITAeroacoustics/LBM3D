#!/usr/bin/env bash
# Independent reference checks and the installed MPI reader. Never starts the GPU solver.
set -euo pipefail
tests=$(cd "$(dirname "$0")" && pwd)
usage() {
    echo "Usage: bash $0 reference | reader POST | axis POST | all POST" >&2
    exit 2
}
case "${1:-}" in
    reference) [[ $# == 1 ]] || usage ;;
    reader|axis|all)
        [[ $# == 2 ]] || usage
        [[ -f "$2" && -x "$2" ]] || { echo "Missing executable: $2" >&2; exit 2; }
        command -v mpirun >/dev/null || { echo "Missing mpirun" >&2; exit 2; }
        ;;
    *) usage ;;
esac
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
run_check() {
    local name=$1 start=$SECONDS
    shift
    echo "RUN $name"
    python3 -B "$tests/check_$name.py" "$@" </dev/null || {
        echo "FAILED $name" >&2
        exit 1
    }
    echo "PASS $name ($((SECONDS - start)) s)"
}
if [[ $1 == reference || $1 == all ]]; then
    run_check clock
    run_check v1
fi
if [[ $1 == reader || $1 == all ]]; then
    run_check versions --post "$2"
fi
if [[ $1 == axis || $1 == all ]]; then
    run_check axis_budget --post "$2"
fi
