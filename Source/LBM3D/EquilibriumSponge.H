#ifndef LBM3D_EQUILIBRIUM_SPONGE_H_
#define LBM3D_EQUILIBRIUM_SPONGE_H_

#include "Equilibrium.H"
#include "Moments.H"

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

namespace lbm3d {

// Maximum dimensionless absorption dt*chi for legacy x-boundary widths.
// Precomputed sparse fields carry their own strengths.
struct SpongeStrengths {
  // TODO(verify): Calibrate against wave reflection and converged sphere loads.
  amrex::Real inlet = 0.15;
  amrex::Real outlet = 0.15;
};

// Xu--Sagaut Type II equilibrium source for cells with a sponge coefficient.
// The source uses the shared far-field reference state and leaves BGK tau
// unchanged. Coefficients are supplied separately by the sparse field.
struct EquilibriumSponge {
  amrex::Real reference_density = 1.0;
  amrex::Real reference_ux = 0.0;
  amrex::Real reference_uy = 0.0;
  amrex::Real reference_uz = 0.0;

  // Eq. (26) with n=m=1/2, solved for collision-time rho* and rho*u*.
  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Moments
  CorrectedMoments(Moments raw, amrex::Real strength) const noexcept {
    amrex::Real const half = 0.5 * strength;
    amrex::Real const inverse = 1.0 / (1.0 + half);
    amrex::Real const rho = (raw.rho + half * reference_density) * inverse;
    amrex::Real const mx =
        (raw.rho * raw.ux + half * reference_density * reference_ux) * inverse;
    amrex::Real const my =
        (raw.rho * raw.uy + half * reference_density * reference_uy) * inverse;
    amrex::Real const mz =
        (raw.rho * raw.uz + half * reference_density * reference_uz) * inverse;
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
