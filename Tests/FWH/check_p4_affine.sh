#!/usr/bin/env bash
set -eu
src=$(realpath "$(dirname "$0")/P4Affine.cu")
cd "$1"
work=$(mktemp -d)
trap 'rm -f "$work/fit";rmdir "$work"' EXIT
nvcc --options-file CMakeFiles/exaflow_objects.dir/includes_CUDA.rsp -DAMREX_SPACEDIM=3 -std=c++20 --expt-relaxed-constexpr --expt-extended-lambda -arch=native "$src" -o "$work/fit"
"$work/fit"
