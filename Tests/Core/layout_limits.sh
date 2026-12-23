#!/usr/bin/env bash
# Link the production host-callable units required by the contract only.
set -euo pipefail
: "${CPU_AMREX:?set CPU_AMREX to the CPU AMReX prefix}"
root=$(cd "$(dirname "$0")"/../.. && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export OMP_NUM_THREADS=1
cd "$root"
mpicxx -std=c++20 -O1 -fopenmp -ffunction-sections -fdata-sections \
  -DAMREX_SPACEDIM=3 -DLBM_DISTRIBUTION_FP32=1 -DLBM_ENABLE_TEST_HOOKS=0 \
  -I"$CPU_AMREX/include" -ISource/{LBM3D,Model,Case,Preprocess,Solver,Refinement,Output} \
  Tests/Core/layout_limits.cpp Source/Solver/PhysicalStateDiagnostics.cpp \
  Source/Refinement/CoarseFineInterfacePlan.cpp \
  Source/LBM3D/{LBM3D,InitializeState,AAWorkPlan,HaloExchange,HaloExchangePlan,ChannelWall,ReflectingBoundary,OpenBoundary}.cpp \
  -Wl,--gc-sections "$CPU_AMREX/lib/libamrex_3d.a" -o "$work/layout_limits"
cd "$work"
./layout_limits
for ranks in 2 4; do
  mpirun --bind-to none -np "$ranks" ./layout_limits
done
