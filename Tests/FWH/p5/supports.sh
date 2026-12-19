#!/usr/bin/env bash
set -euo pipefail
p=$(cd "$(dirname "$0")" && pwd)
src="$p/../../../Source"
: "${CPU_AMREX:?set CPU_AMREX to the CPU AMReX prefix}"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
c++ -std=c++20 -I"$src/Model" "$p/clock.cpp" -o "$work/clock"
"$work/clock"
mpic++ -std=c++20 -DLBM_DISTRIBUTION_FP32=1 -O1 -fopenmp \
  -ffunction-sections -fdata-sections -Wl,--gc-sections \
  -I"$CPU_AMREX/include" -I"$src"/{Sampling,Case,Model,LBM3D} \
  "$p/supports.cpp" "$CPU_AMREX/lib/libamrex.a" -o "$work/supports"
(cd "$work" && ./supports && mpirun --bind-to none -np 2 ./supports)
