#ifndef LBM3D_FORCING_H_
#define LBM3D_FORCING_H_

#include <AMReX_GpuContainers.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

#include "Moments.H"

namespace lbm3d {

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Moments ApplyHalfForce(
    Moments moments, amrex::GpuArray<amrex::Real, 3> const& impulse) noexcept {
  amrex::Real const half_inverse_rho = amrex::Real(0.5) / moments.rho;
  moments.ux += impulse[0] * half_inverse_rho;
  moments.uy += impulse[1] * half_inverse_rho;
  moments.uz += impulse[2] * half_inverse_rho;
  return moments;
}

// Guo forcing for D3Q19, c_s^2 = 1/3. The impulse already includes dt.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
GuoSourceFromProjection(amrex::Real cu, amrex::Real weight, int cx, int cy,
                        int cz, Moments const& moments,
                        amrex::GpuArray<amrex::Real, 3> const& impulse,
                        amrex::Real tau) noexcept {
  amrex::Real const cf = cx * impulse[0] + cy * impulse[1] + cz * impulse[2];
  amrex::Real const uf = moments.ux * impulse[0] + moments.uy * impulse[1] +
                         moments.uz * impulse[2];
  return (amrex::Real(1.0) - amrex::Real(0.5) / tau) * weight *
         (amrex::Real(3.0) * (cf - uf) + amrex::Real(9.0) * cu * cf);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE amrex::Real
GuoSource(amrex::Real weight, int cx, int cy, int cz, Moments const& moments,
          amrex::GpuArray<amrex::Real, 3> const& impulse,
          amrex::Real tau) noexcept {
  return GuoSourceFromProjection(cx * moments.ux + cy * moments.uy +
                                     cz * moments.uz,
                                 weight, cx, cy, cz, moments, impulse, tau);
}
} // namespace lbm3d

#endif
