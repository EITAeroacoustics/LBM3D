#ifndef LBM3D_DISTRIBUTION_H_
#define LBM3D_DISTRIBUTION_H_

#include <AMReX_MultiFab.H>
#include <AMReX_GpuQualifiers.H>

namespace lbm3d {

#ifdef LBM_DISTRIBUTION_FP32
using Population = float;
using DistributionFab = amrex::fMultiFab;
inline constexpr char const* populationRepresentation = "rest_deviation";
#else
using Population = amrex::Real;
using DistributionFab = amrex::MultiFab;
inline constexpr char const* populationRepresentation = "physical";
#endif

// The FP32 variant stores g_q = f_q - f_eq,q(rho=1, u=0) = f_q - w_q.
// Rest-equilibrium weights are equal for opposite D3Q19 directions, so AA
// reversal and compact halo exchange can operate directly on stored g_q.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
amrex::Real DecodePopulation(Population stored,
                             amrex::Real rest_weight) noexcept {
#ifdef LBM_DISTRIBUTION_FP32
  return static_cast<amrex::Real>(stored) + rest_weight;
#else
  (void)rest_weight;
  return stored;
#endif
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Population EncodePopulation(amrex::Real physical,
                            amrex::Real rest_weight) noexcept {
#ifdef LBM_DISTRIBUTION_FP32
  return static_cast<Population>(physical - rest_weight);
#else
  (void)rest_weight;
  return physical;
#endif
}

} // namespace lbm3d

#endif
