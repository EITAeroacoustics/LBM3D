#ifndef LBM3D_EQUILIBRIUM_SPONGE_H_
#define LBM3D_EQUILIBRIUM_SPONGE_H_

#include "Equilibrium.H"
#include "Moments.H"

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

namespace lbm3d {

// Xu--Sagaut Type II equilibrium source for cells with a sponge coefficient.
// The source uses the shared far-field reference state and leaves BGK tau
// unchanged. Coefficients are supplied separately by the sparse field.
struct EquilibriumSponge {
  amrex::Real reference_density = 1.0;
  amrex::Real reference_ux = 0.0;
  amrex::Real reference_uy = 0.0;
  amrex::Real reference_uz = 0.0;
  // Borrowed device table for initialized solver levels.
  amrex::Real const* reference_values = nullptr;

  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
  CorrectedDensity(amrex::Real rho, amrex::Real strength) const noexcept {
    amrex::Real const half = 0.5 * strength;
    return (rho + half * reference_density) * (1.0 / (1.0 + half));
  }

  // Eq. (26) with n=m=1/2, solved for collision-time rho* and rho*u*.
  // Physical Guo forcing is excluded wherever sponge strength is positive.
  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Moments
  CorrectedMoments(Moments pre_sponge, amrex::Real strength) const noexcept {
    amrex::Real const half = 0.5 * strength;
    amrex::Real const inverse = 1.0 / (1.0 + half);
    amrex::Real const rho = CorrectedDensity(pre_sponge.rho, strength);
    amrex::Real const mx = (pre_sponge.rho * pre_sponge.ux +
                            half * reference_density * reference_ux) *
                           inverse;
    amrex::Real const my = (pre_sponge.rho * pre_sponge.uy +
                            half * reference_density * reference_uy) *
                           inverse;
    amrex::Real const mz = (pre_sponge.rho * pre_sponge.uz +
                            half * reference_density * reference_uz) *
                           inverse;
    return {rho, mx / rho, my / rho, mz / rho};
  }
  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
  SourcePopulation(amrex::Real weight, int cx, int cy, int cz,
                   Moments corrected, amrex::Real strength) const noexcept {
    return strength * (Equilibrium(weight, cx, cy, cz, reference_density,
                                   reference_ux, reference_uy, reference_uz) -
                       Equilibrium(weight, cx, cy, cz, corrected.rho,
                                   corrected.ux, corrected.uy, corrected.uz));
  }
};

} // namespace lbm3d

#endif
