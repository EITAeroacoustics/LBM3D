#ifndef LBM3D_EQUILIBRIUM_H_
#define LBM3D_EQUILIBRIUM_H_

#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

namespace lbm3d {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
EquilibriumFromProjection(amrex::Real weight, amrex::Real cu, amrex::Real rho,
                          amrex::Real ux, amrex::Real uy, amrex::Real uz) {
  amrex::Real const speed_squared = ux * ux + uy * uy + uz * uz;
  return weight * rho *
         (1.0 + 3.0 * cu + 4.5 * cu * cu + 4.5 * cu * cu * cu -
          1.5 * speed_squared - 4.5 * speed_squared * cu);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
Equilibrium(amrex::Real weight, amrex::Real cx, amrex::Real cy, amrex::Real cz,
            amrex::Real rho, amrex::Real ux, amrex::Real uy, amrex::Real uz) {
  return EquilibriumFromProjection(weight, cx * ux + cy * uy + cz * uz, rho, ux,
                                   uy, uz);
}
} // namespace lbm3d

#endif
