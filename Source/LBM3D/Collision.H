#ifndef LBM3D_COLLISION_H_
#define LBM3D_COLLISION_H_

#include <AMReX_GpuContainers.H>
#include <AMReX_GpuQualifiers.H>

#include "Forcing.H"
#include "Equilibrium.H"
#include "EquilibriumSponge.H"
#include "Moments.H"

namespace lbm3d {

template <bool Forced>
AMREX_GPU_DEVICE AMREX_FORCE_INLINE amrex::Real PostCollisionPopulation(
    amrex::Real incoming, amrex::Real weight, int cx, int cy, int cz,
    Moments const& moments, amrex::Real tau,
    amrex::GpuArray<amrex::Real, 3> const& force_impulse) noexcept {
  amrex::Real const cu = cx * moments.ux + cy * moments.uy + cz * moments.uz;
  amrex::Real const equilibrium = lbm3d::EquilibriumFromProjection(
      weight, cu, moments.rho, moments.ux, moments.uy, moments.uz);
  amrex::Real post_collision = incoming - (incoming - equilibrium) / tau;
  if constexpr (Forced) {
    post_collision += GuoSourceFromProjection(cu, weight, cx, cy, cz, moments,
                                              force_impulse, tau);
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
      // Type II shifts density and momentum. Its source would enter the
      // uncorrected LES stress. Keep molecular tau here and in SampleSponge.
      m_tau = relaxation.tau;
    } else {
      if constexpr (Forced)
        m_moments = ApplyHalfForce(m_moments, m_force_impulse);
      m_tau = relaxation.template EffectiveTau<Forced>(incoming, m_moments, cx,
                                                       cy, cz, force_impulse);
    }
  }

  AMREX_GPU_DEVICE AMREX_FORCE_INLINE amrex::Real
  PopulationAfterCollision(amrex::Real incoming, amrex::Real weight, int cx,
                           int cy, int cz, int q = -1) const noexcept {
    if constexpr (Sponge) {
      amrex::Real const equilibrium =
          Equilibrium(weight, cx, cy, cz, m_moments.rho, m_moments.ux,
                      m_moments.uy, m_moments.uz);
      amrex::Real result = incoming - (incoming - equilibrium) / m_tau;
      amrex::Real const reference =
          q >= 0 && m_sponge.reference_values
              ? m_sponge.reference_values[q]
              : Equilibrium(weight, cx, cy, cz, m_sponge.reference_density,
                            m_sponge.reference_ux, m_sponge.reference_uy,
                            m_sponge.reference_uz);
      result += m_strength * (reference - equilibrium);
      return result;
    }
    return PostCollisionPopulation<Forced>(incoming, weight, cx, cy, cz,
                                           m_moments, m_tau, m_force_impulse);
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
