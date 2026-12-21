#!/usr/bin/env bash
# Run the same host drivers with idle ranks, including odd-step restoration.
set -euo pipefail
: "${CPU_AMREX:?set CPU_AMREX to the CPU AMReX prefix}"
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export OMP_NUM_THREADS=1
mpicxx -std=c++20 -O1 -fopenmp -DLBM_DISTRIBUTION_FP32=1 -DLBM_ENABLE_TEST_HOOKS=0 \
  -I"$CPU_AMREX/include" -ISource/{LBM3D,Model,Solver,Refinement,Case} \
  Tests/Core/collective_callback_contract.cpp Source/{LBM3D,Solver,Refinement}/*.cpp \
  "$CPU_AMREX/lib/libamrex_3d.a" -o "$work/callback"
cd "$work"
timeout 30 ./callback
for ranks in 2 4; do
  timeout 30 mpirun --bind-to none -np "$ranks" ./callback
done
