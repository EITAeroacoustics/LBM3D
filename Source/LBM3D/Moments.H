#ifndef LBM3D_MOMENTS_H_
#define LBM3D_MOMENTS_H_

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include "D3Q19.H"

namespace lbm3d {

// Macroscopic values used by collision and diagnostics. Case input only needs
// to provide the same rho/velocity fields; it does not define this core type.
struct Moments {
  amrex::Real rho;
  amrex::Real ux;
  amrex::Real uy;
  amrex::Real uz;
};

template <typename X, typename Y, typename Z>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Moments
ComputeMoments(amrex::Real const* populations, X const& cx, Y const& cy,
               Z const& cz) noexcept {
  amrex::Real rho = 0.0;
  amrex::Real mx = 0.0;
  amrex::Real my = 0.0;
  amrex::Real mz = 0.0;
  for (int q = 0; q < d3q19::ndir; ++q) {
    amrex::Real const fq = populations[q];
    rho += fq;
    mx += cx[q] * fq;
    my += cy[q] * fq;
    mz += cz[q] * fq;
  }
  return {rho, mx / rho, my / rho, mz / rho};
}

} // namespace lbm3d

#endif
