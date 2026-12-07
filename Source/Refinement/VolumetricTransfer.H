#ifndef LBM3D_VOLUMETRIC_TRANSFER_H_
#define LBM3D_VOLUMETRIC_TRANSFER_H_

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

namespace lbm3d::volumetric {

inline constexpr amrex::Real minimum_child_fraction = 1.e-6;

// A coarse voxel contains eight fine voxels. These routines act on physical
// populations, before FP32 deviation encoding and independently of AA parity.
// The caller owns the two fine substeps and routes each directional population
// through the coarse/fine interface exactly once.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool
LimitSlopesForPositiveChildren(amrex::Real mean, amrex::Real& gradient_x,
                               amrex::Real& gradient_y,
                               amrex::Real& gradient_z) noexcept {
  if (mean <= 0.0) {
    // A nonpositive mean cannot produce eight positive children while
    // preserving their average.
    gradient_x = gradient_y = gradient_z = 0.0;
    return true;
  }
  amrex::Real const abs_x = gradient_x < 0.0 ? -gradient_x : gradient_x;
  amrex::Real const abs_y = gradient_y < 0.0 ? -gradient_y : gradient_y;
  amrex::Real const abs_z = gradient_z < 0.0 ? -gradient_z : gradient_z;
  amrex::Real const excursion = 0.25 * (abs_x + abs_y + abs_z);
  amrex::Real const allowed_excursion = mean * (1.0 - minimum_child_fraction);
  if (excursion <= allowed_excursion) {
    return false;
  }
  // One common factor preserves the eight-child mean of each physical f_q.
  // The most depleted child retains the minimum fraction of its donor.
  amrex::Real const scale = allowed_excursion / excursion;
  gradient_x *= scale;
  gradient_y *= scale;
  gradient_z *= scale;
  return true;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
Explode(amrex::Real coarse_population, amrex::Real gradient_x,
        amrex::Real gradient_y, amrex::Real gradient_z, int child_x,
        int child_y, int child_z) noexcept {
  return coarse_population + (child_x ? 0.25 : -0.25) * gradient_x +
         (child_y ? 0.25 : -0.25) * gradient_y +
         (child_z ? 0.25 : -0.25) * gradient_z;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
Coalesce(amrex::Real const* fine_populations) noexcept {
  amrex::Real total = 0.0;
  for (int child = 0; child < 8; ++child) {
    total += fine_populations[child];
  }
  return total * 0.125;
}

} // namespace lbm3d::volumetric

#endif
