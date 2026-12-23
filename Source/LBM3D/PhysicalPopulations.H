#ifndef LBM3D_PHYSICAL_POPULATIONS_H_
#define LBM3D_PHYSICAL_POPULATIONS_H_

#include <RelaxationPolicy.H>
#include <AMReX_Array4.H>
#include <AMReX_GpuContainers.H>

#include <D3Q19.H>

#include "Forcing.H"
#include "Collision.H"
#include "Distribution.H"
#include "Moments.H"
#include "SpongeForceMask.H"

namespace lbm3d {

// Read-only view of physical f_q at a valid cell after a completed AA step.
// At even steps q is local. At odd steps q lives in the upstream neighbor's
// opposite slot, which may be a ghost written by that same odd step. Read
// only after the solver has completed its phase-matched halo exchange.
// This snapshot captures AA parity. It expires at the next AdvanceOneStep();
// finish any asynchronous reads before advancing and request a new reader.
class PhysicalPopulationReader {
public:
  template <typename Launch>
  void WithRelaxation(amrex::Real tau, Launch&& launch) const {
    DispatchRelaxation(tau, m_relaxation, launch);
  }

  bool HasBodyForce() const noexcept {
    return m_force_impulse[0] != 0.0 || m_force_impulse[1] != 0.0 ||
           m_force_impulse[2] != 0.0;
  }

  AMREX_GPU_DEVICE AMREX_FORCE_INLINE amrex::Real
  Read(amrex::Array4<Population const> const& stored, int i, int j, int k,
       int q) const noexcept {
    return ReadLink(stored, i, j, k, q, m_stencil->cx[q], m_stencil->cy[q],
                    m_stencil->cz[q], m_stencil->opposite[q],
                    m_stencil->weights[q]);
  }

  // Valid only in exterior boundary closure, after collision and Halo.
  // For a missing incoming q, its reverse has streamed out. Read only the
  // surviving outgoing slot: the incoming slot may not be initialized yet.
  AMREX_GPU_DEVICE AMREX_FORCE_INLINE amrex::Real
  ReadEscaped(amrex::Array4<Population const> const& stored, int i, int j,
              int k, int incoming) const noexcept {
    int const q = m_stencil->opposite[incoming];
    auto const value = m_flipped
                           ? stored(i, j, k, incoming)
                           : stored(i + m_stencil->cx[q], j + m_stencil->cy[q],
                                    k + m_stencil->cz[q], q);
    return DecodePopulation(value, m_stencil->weights[q]);
  }

  struct PlanarWallPair {
    amrex::Real outgoing, reflected;
  };

  // Only immediately after a planar Spalding advance. The two physical
  // populations share one weight. Read both surviving slots once, then
  // assign their roles using completed-step parity. Neither auxiliary
  // slot is guaranteed to be available in a restored or initial state.
  AMREX_GPU_DEVICE AMREX_FORCE_INLINE PlanarWallPair
  ReadPlanarWallPair(amrex::Array4<Population const> const& stored, int i,
                     int j, int k, int q) const noexcept {
    constexpr auto cx = d3q19::cx;
    constexpr auto cy = d3q19::cy;
    constexpr auto cz = d3q19::cz;
    constexpr auto opposite = d3q19::opposite;
    constexpr auto weights = d3q19::weight_numerators;
    amrex::Real const weight =
        amrex::Real(weights[q]) / d3q19::weight_denominator;
    auto const local = DecodePopulation(stored(i, j, k, opposite[q]), weight);
    auto const ghost =
        DecodePopulation(stored(i + cx[q], j + cy[q], k + cz[q], q), weight);
    return m_flipped ? PlanarWallPair{local, ghost}
                     : PlanarWallPair{ghost, local};
  }

  AMREX_GPU_DEVICE AMREX_FORCE_INLINE void
  ReadCell(amrex::Array4<Population const> const& stored, int i, int j, int k,
           amrex::Real* values) const noexcept {
    for (int q = 0; q < d3q19::ndir; ++q) {
      values[q] = Read(stored, i, j, k, q);
    }
  }

  // Moments of stored f_q, with the Guo half-force correction outside active
  // sponge cells. Type II collision moments have no separate stored field.
  AMREX_GPU_DEVICE AMREX_FORCE_INLINE Moments
  MomentsFrom(amrex::Real const* values, int local_box, int i, int j,
              int k) const noexcept {
    return CorrectVelocity(ComputeMoments(values, m_stencil->cx.data(),
                                          m_stencil->cy.data(),
                                          m_stencil->cz.data()),
                           local_box, i, j, k);
  }

  AMREX_GPU_DEVICE AMREX_FORCE_INLINE Moments
  ReadMoments(amrex::Array4<Population const> const& stored, int local_box,
              int i, int j, int k) const noexcept {
    amrex::Real values[d3q19::ndir];
    ReadCell(stored, i, j, k, values);
    return MomentsFrom(values, local_box, i, j, k);
  }

  // Dense face sampling uses all 19 links. Fold the stencil into the
  // kernel to avoid carrying direction tables across the wall-law solve.
  AMREX_GPU_DEVICE AMREX_FORCE_INLINE Moments
  ReadFixedMoments(amrex::Array4<Population const> const& stored, int local_box,
                   int i, int j, int k) const noexcept {
    constexpr auto cx = d3q19::cx;
    constexpr auto cy = d3q19::cy;
    constexpr auto cz = d3q19::cz;
    constexpr auto opposite = d3q19::opposite;
    constexpr auto weights = d3q19::weight_numerators;
    amrex::Real values[d3q19::ndir];
    for (int q = 0; q < d3q19::ndir; ++q) {
      amrex::Real const weight =
          amrex::Real(weights[q]) / d3q19::weight_denominator;
      values[q] = ReadLink(stored, i, j, k, q, cx[q], cy[q], cz[q], opposite[q],
                           weight);
    }
    return CorrectVelocity(
        ComputeMoments(values, cx.data(), cy.data(), cz.data()), local_box, i,
        j, k);
  }

  // Recompute BGK/Guo postcollision values at one valid cell in FP64.
  // Call only where no additional collision source, such as a sponge,
  // applies; this reader has no access to those source coefficients.
  template <bool Forced, typename Relaxation>
  AMREX_GPU_DEVICE AMREX_FORCE_INLINE void ReadPostCollisionCell(
      amrex::Array4<Population const> const& stored, int local_box, int i,
      int j, int k, Relaxation const& relaxation, amrex::Real* values,
      int directions = (1 << d3q19::ndir) - 1) const noexcept {
    amrex::Real incoming[d3q19::ndir];
    ReadCell(stored, i, j, k, incoming);
    auto const impulse = m_force_mask.Active(local_box, i, j, k)
                             ? amrex::GpuArray<amrex::Real, 3>{0.0, 0.0, 0.0}
                             : m_force_impulse;
    // As in AdvanceCell, fold fixed D3Q19 products at compile time.
    // Keep parity-dependent gathering in ReadCell.
    constexpr auto cx = d3q19::cx;
    constexpr auto cy = d3q19::cy;
    constexpr auto cz = d3q19::cz;
    CellCollision<Forced> const collision(incoming, cx.data(), cy.data(),
                                          cz.data(), relaxation, impulse,
                                          EquilibriumSponge{}, 0.0);
    for (int q = 0; q < d3q19::ndir; ++q) {
      // Only the outputs are sparse. Moments and relaxation always use
      // the full incoming cell in their original order.
      if (directions & (1 << q))
        values[q] = collision.PopulationAfterCollision(
            incoming[q], m_stencil->weights[q], cx[q], cy[q], cz[q], q);
    }
  }

private:
  friend class LBM3D;

  AMREX_GPU_DEVICE AMREX_FORCE_INLINE amrex::Real
  ReadLink(amrex::Array4<Population const> const& stored, int i, int j, int k,
           int q, int cx, int cy, int cz, int opposite,
           amrex::Real weight) const noexcept {
    Population const value = m_flipped
                                 ? stored(i - cx, j - cy, k - cz, opposite)
                                 : stored(i, j, k, q);
    return DecodePopulation(value, weight);
  }

  AMREX_GPU_DEVICE AMREX_FORCE_INLINE Moments CorrectVelocity(
      Moments moments, int local_box, int i, int j, int k) const noexcept {
    if (!m_force_mask.Active(local_box, i, j, k))
      moments = ApplyHalfForce(moments, m_force_impulse);
    return moments;
  }

  PhysicalPopulationReader(detail::PopulationStencil const* stencil,
                           bool flipped,
                           amrex::GpuArray<amrex::Real, 3> force_impulse,
                           SpongeForceMask force_mask,
                           RelaxationParameters relaxation) noexcept
      : m_stencil(stencil), m_flipped(flipped), m_force_impulse(force_impulse),
        m_force_mask(force_mask), m_relaxation(relaxation) {}

  detail::PopulationStencil const* m_stencil;
  bool m_flipped;
  amrex::GpuArray<amrex::Real, 3> m_force_impulse;
  SpongeForceMask m_force_mask;
  RelaxationParameters m_relaxation;
};

} // namespace lbm3d

#endif
