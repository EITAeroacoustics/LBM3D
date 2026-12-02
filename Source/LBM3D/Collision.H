#ifndef LBM3D_COLLISION_H_
#define LBM3D_COLLISION_H_

#include <AMReX_GpuContainers.H>
#include <AMReX_GpuQualifiers.H>

#include "BodyForce.H"
#include "Equilibrium.H"
#include "Moments.H"

namespace lbm3d {

template <bool Forced>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE amrex::Real PostCollisionPopulation(
    amrex::Real incoming, amrex::Real weight, int cx, int cy, int cz,
    Moments const& moments, amrex::Real tau,
    amrex::GpuArray<amrex::Real, 3> const& force_impulse) noexcept {
  amrex::Real const equilibrium = lbm3d::Equilibrium(
      weight, cx, cy, cz, moments.rho, moments.ux, moments.uy, moments.uz);
  amrex::Real post_collision = incoming - (incoming - equilibrium) / tau;
  if constexpr (Forced) {
    post_collision +=
        GuoSource(weight, cx, cy, cz, moments, force_impulse, tau);
  }
  return post_collision;
}

} // namespace lbm3d

#endif
