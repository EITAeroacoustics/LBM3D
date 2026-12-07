#ifndef LBM3D_PHYSICAL_POPULATIONS_H_
#define LBM3D_PHYSICAL_POPULATIONS_H_

#include <AMReX_Array4.H>
#include <AMReX_GpuContainers.H>

#include <D3Q19.H>

#include "Forcing.H"
#include "Collision.H"
#include "Distribution.H"
#include "Moments.H"

namespace lbm3d {

// Read-only view of physical f_q at a valid cell after a completed AA step.
// At even steps q is local. At odd steps q lives in the upstream neighbor's
// opposite slot; the one-cell halo must have been filled before reading.
// This snapshot captures AA parity. It expires at the next AdvanceOneStep();
// finish any asynchronous reads before advancing and request a new reader.
class PhysicalPopulationReader {
public:
  bool HasBodyForce() const noexcept {
    return m_force_impulse[0] != 0.0 || m_force_impulse[1] != 0.0 ||
           m_force_impulse[2] != 0.0;
  }

  AMREX_GPU_DEVICE AMREX_FORCE_INLINE amrex::Real
  Read(amrex::Array4<Population const> const& stored, int i, int j, int k,
       int q) const noexcept {
    Population const value =
        m_flipped ? stored(i - m_cx[q], j - m_cy[q], k - m_cz[q], m_opposite[q])
                  : stored(i, j, k, q);
    return DecodePopulation(value, m_weights[q]);
  }

  AMREX_GPU_DEVICE AMREX_FORCE_INLINE void
  ReadCell(amrex::Array4<Population const> const& stored, int i, int j, int k,
           amrex::Real* values) const noexcept {
    for (int q = 0; q < d3q19::ndir; ++q) {
      values[q] = Read(stored, i, j, k, q);
    }
  }

  AMREX_GPU_DEVICE AMREX_FORCE_INLINE Moments
  MomentsFrom(amrex::Real const* values) const noexcept {
    return ApplyHalfForce(ComputeMoments(values, m_cx, m_cy, m_cz),
                          m_force_impulse);
  }

  AMREX_GPU_DEVICE AMREX_FORCE_INLINE Moments
  ReadMoments(amrex::Array4<Population const> const& stored, int i, int j,
              int k) const noexcept {
    amrex::Real values[d3q19::ndir];
    ReadCell(stored, i, j, k, values);
    return MomentsFrom(values);
  }

  // Recompute one post-collision population from the completed AA state.
  // The caller owns the source valid cell and receives the same moments used
  // for its collision; this does not modify the distribution.
  template <bool Forced>
  AMREX_GPU_DEVICE AMREX_FORCE_INLINE amrex::Real
  ReadPostCollision(amrex::Array4<Population const> const& stored, int i, int j,
                    int k, int q, amrex::Real tau,
                    Moments& moments) const noexcept {
    amrex::Real incoming[d3q19::ndir];
    ReadCell(stored, i, j, k, incoming);
    moments = MomentsFrom(incoming);
    return PostCollisionPopulation<Forced>(incoming[q], m_weights[q], m_cx[q],
                                           m_cy[q], m_cz[q], moments, tau,
                                           m_force_impulse);
  }

  // Recompute all directions at one valid cell. Decode its AA state and
  // evaluate the collision moments once; the output remains FP64.
  template <bool Forced>
  AMREX_GPU_DEVICE AMREX_FORCE_INLINE void
  ReadPostCollisionCell(amrex::Array4<Population const> const& stored, int i,
                        int j, int k, amrex::Real tau,
                        amrex::Real* values) const noexcept {
    amrex::Real incoming[d3q19::ndir];
    ReadCell(stored, i, j, k, incoming);
    Moments const moments = MomentsFrom(incoming);
    for (int q = 0; q < d3q19::ndir; ++q) {
      values[q] = PostCollisionPopulation<Forced>(
          incoming[q], m_weights[q], m_cx[q], m_cy[q], m_cz[q], moments, tau,
          m_force_impulse);
    }
  }

private:
  friend class LBM3D;

  PhysicalPopulationReader(
      amrex::Real const* weights, int const* cx, int const* cy, int const* cz,
      amrex::GpuArray<int, d3q19::ndir> opposite, bool flipped,
      amrex::GpuArray<amrex::Real, 3> force_impulse) noexcept
      : m_weights(weights), m_cx(cx), m_cy(cy), m_cz(cz), m_opposite(opposite),
        m_flipped(flipped), m_force_impulse(force_impulse) {}

  amrex::Real const* m_weights;
  int const* m_cx;
  int const* m_cy;
  int const* m_cz;
  amrex::GpuArray<int, d3q19::ndir> m_opposite;
  bool m_flipped;
  amrex::GpuArray<amrex::Real, 3> m_force_impulse;
};

} // namespace lbm3d

#endif
