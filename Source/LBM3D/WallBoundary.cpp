#include "WallBoundary.H"

#include <AMReX_BoxList.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>

using namespace amrex;

namespace lbm3d {

WallBoundary::WallBoundary(DistributionFab& distribution, Box const& domain,
                           BoundaryConditions const& boundary)
    : m_distribution(distribution), m_wall_cells(distribution.local_size()) {
  for (int d = 0; d < 3; ++d) {
    m_domain_lo[d] = domain.smallEnd(d);
    m_domain_hi[d] = domain.bigEnd(d);
    m_wall_lo[d] = boundary.lo[d] == BoundaryCondition::NoSlipWall;
    m_wall_hi[d] = boundary.hi[d] == BoundaryCondition::NoSlipWall;
  }
  for (int q = 0; q < d3q19::ndir; ++q) {
    m_cx[q] = d3q19::cx[q];
    m_cy[q] = d3q19::cy[q];
    m_cz[q] = d3q19::cz[q];
    m_opposite[q] = d3q19::opposite[q];
  }

  auto const& boxes = distribution.boxArray();
  for (MFIter mfi(distribution, false); mfi.isValid(); ++mfi) {
    int const local_box = distribution.localindex(mfi.index());
    BoxList faces;
    for (int d = 0; d < 3; ++d) {
      if (m_wall_lo[d]) {
        Box face = domain;
        face.setBig(d, domain.smallEnd(d));
        Box const cells = boxes[mfi.index()] & face;
        if (cells.ok()) {
          faces.push_back(cells);
        }
      }
      if (m_wall_hi[d]) {
        Box face = domain;
        face.setSmall(d, domain.bigEnd(d));
        Box const cells = boxes[mfi.index()] & face;
        if (cells.ok()) {
          faces.push_back(cells);
        }
      }
    }
    // Corner cells may belong to several faces. Visit each cell once so a
    // diagonal population crossing two walls is reflected exactly once.
    for (Box const& cells : removeOverlap(faces)) {
      m_wall_cells[local_box].push_back(cells);
    }
  }
}

void WallBoundary::Apply(bool old_step_even) {
  auto const lo = m_domain_lo;
  auto const hi = m_domain_hi;
  auto const wall_lo = m_wall_lo;
  auto const wall_hi = m_wall_hi;
  auto const cx = m_cx;
  auto const cy = m_cy;
  auto const cz = m_cz;
  auto const opposite = m_opposite;

  for (MFIter mfi(m_distribution, false); mfi.isValid(); ++mfi) {
    int const local_box = m_distribution.localindex(mfi.index());
    auto const state = m_distribution[mfi].array();
    for (Box const& cells : m_wall_cells[local_box]) {
      ParallelFor(cells, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
        for (int q = 1; q < d3q19::ndir; ++q) {
          int const ni = i + cx[q];
          int const nj = j + cy[q];
          int const nk = k + cz[q];
          bool const crosses_wall =
              (wall_lo[0] && ni < lo[0]) || (wall_hi[0] && ni > hi[0]) ||
              (wall_lo[1] && nj < lo[1]) || (wall_hi[1] && nj > hi[1]) ||
              (wall_lo[2] && nk < lo[2]) || (wall_hi[2] && nk > hi[2]);
          if (crosses_wall) {
            if (old_step_even) {
              state(ni, nj, nk, q) = state(i, j, k, opposite[q]);
            } else {
              state(i, j, k, opposite[q]) = state(ni, nj, nk, q);
            }
          }
        }
      });
    }
  }
  // The next step may use different collision streams.
  Gpu::streamSynchronize();
}

} // namespace lbm3d
