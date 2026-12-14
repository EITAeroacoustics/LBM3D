#ifndef LBM3D_COLLISION_H_
#define LBM3D_COLLISION_H_

#include <AMReX_GpuContainers.H>
#include <AMReX_GpuQualifiers.H>

#include "Forcing.H"
#include "Equilibrium.H"
#include "EquilibriumSponge.H"
#include "Moments.H"
#include "Smagorinsky.H"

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

// The level supplies molecular tau. A local model sees physical FP64
// populations and collision-time moments, never AA slots or ghost cells.
struct MolecularRelaxation {
  amrex::Real tau;

  template <bool Forced>
  AMREX_GPU_DEVICE AMREX_FORCE_INLINE amrex::Real
  EffectiveTau(amrex::Real const*, Moments const&, int const*, int const*,
               int const*,
               amrex::GpuArray<amrex::Real, 3> const&) const noexcept {
    return tau;
  }
};

// Dispatch on the host, outside GPU cell loops, for both AA and IBM.
template <typename Launch>
void DispatchRelaxation(amrex::Real tau, amrex::Real cs, Launch&& launch) {
  if (cs == 0.0) {
    launch(MolecularRelaxation{tau});
  } else {
    launch(SmagorinskyRelaxation{tau, cs * cs});
  }
}

// Prepare once per cell, then evaluate directions directly into the caller's
// storage. Both AA and postcollision sampling use this same ordering.
// Sponge=true is only for positive strength. Zero strength uses regular BGK.
template <bool Forced, bool Sponge = false> class CellCollision {
public:
  template <typename Relaxation>
  AMREX_GPU_DEVICE AMREX_FORCE_INLINE
  CellCollision(amrex::Real const* incoming, int const* cx, int const* cy,
                int const* cz, Relaxation const& relaxation,
                amrex::GpuArray<amrex::Real, 3> const& force_impulse,
                EquilibriumSponge const& sponge, amrex::Real strength) noexcept
      : m_moments(ComputeMoments(incoming, cx, cy, cz)),
        m_force_impulse(force_impulse), m_sponge(sponge), m_strength(strength) {
    if constexpr (Sponge) {
      m_moments = m_sponge.CorrectedMoments(m_moments, m_strength);
    } else if constexpr (Forced) {
      m_moments = ApplyHalfForce(m_moments, m_force_impulse);
    }
    constexpr bool apply_force = Forced && !Sponge;
    m_tau = relaxation.template EffectiveTau<apply_force>(
        incoming, m_moments, cx, cy, cz, force_impulse);
  }

  AMREX_GPU_DEVICE AMREX_FORCE_INLINE amrex::Real
  PopulationAfterCollision(amrex::Real incoming, amrex::Real weight, int cx,
                           int cy, int cz) const noexcept {
    constexpr bool apply_force = Forced && !Sponge;
    amrex::Real result = PostCollisionPopulation<apply_force>(
        incoming, weight, cx, cy, cz, m_moments, m_tau, m_force_impulse);
    if constexpr (Sponge) {
      result +=
          m_sponge.SourcePopulation(weight, cx, cy, cz, m_moments, m_strength);
    }
    return result;
  }

private:
  Moments m_moments;
  amrex::GpuArray<amrex::Real, 3> m_force_impulse;
  EquilibriumSponge m_sponge;
  amrex::Real m_strength;
  amrex::Real m_tau;
};

} // namespace lbm3d

#endif
