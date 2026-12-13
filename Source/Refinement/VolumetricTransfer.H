#ifndef LBM3D_VOLUMETRIC_TRANSFER_H_
#define LBM3D_VOLUMETRIC_TRANSFER_H_

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

namespace lbm3d::volumetric {

// Chen et al. (2006), Eqs. (4)-(7). Project the interface difference
// perpendicular to the physical lattice direction before splitting f_q.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
ProjectGradient(int cx, int cy, int cz, amrex::Real& dx, amrex::Real& dy,
                amrex::Real& dz) noexcept {
  int const norm_squared = cx * cx + cy * cy + cz * cz;
  if (norm_squared == 0) {
    dx = dy = dz = 0;
    return;
  }
  amrex::Real const along = (dx * cx + dy * cy + dz * cz) / norm_squared;
  dx -= along * cx;
  dy -= along * cy;
  dz -= along * cz;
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
