#ifndef LBM3D_TESTS_WALL_SUPPORT_H_
#define LBM3D_TESTS_WALL_SUPPORT_H_

#include "EbTransport.H"
#include "TestCheck.H"
#include <Collision.H>
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <vector>

namespace lbm3d::tests {

// One rank only. Stream the single-hit quadrature directly to the LP audit.
// No field dumps, persistent geometry or modifications to EB2 transport.
class WallSupport {
  using Cell = amrex::IntVect;
  struct Record {
    Cell fine;
    int cell, step, corner, q, cuts;
    double volume;
  };
  std::vector<Record> m_pending;
  int m_steps = 0;
  case_io::Point3 m_center{};

  int Key(Cell const& point) const {
    int const width = 12 * m_steps;
    return (point[0] * width + point[1]) * width + point[2];
  }

public:
  void Initialize(int steps, double shift) {
    LBM_TEST_CHECK(amrex::ParallelDescriptor::NProcs() == 1);
    m_steps = steps;
    m_center = {6.1 + shift, 6.2, 5.95};
    std::cout << std::setprecision(17);
    for (int q = 0; q < d3q19::ndir; ++q)
      std::cout << "direction " << q << " " << d3q19::cx[q] << " "
                << d3q19::cy[q] << " " << d3q19::cz[q] << " "
                << d3q19::weight_numerators[q] << '\n';
  }

  void Trace(Cell const& fine, Cell const& here, case_io::Point3 const& start,
             int q, int hits, int step, double volume, int cuts) {
    LBM_TEST_CHECK(hits == 1 && step >= 0 && step < m_steps && cuts);
    auto const lower = amrex::coarsen(fine, m_steps) * m_steps;
    int corner = 0;
    for (int d = 0; d < 3; ++d) {
      double const phase = start[d] - (fine[d] - lower[d]);
      LBM_TEST_CHECK(phase == 0. || phase == 1.);
      if (phase == 1.)
        corner |= 1 << d;
    }
    m_pending.push_back({fine, Key(here), step, corner, q, cuts, volume});
  }

  void Flush(case_io::EbTransportCell const& cell,
             preprocess::EbTransportView const& view,
             amrex::Array4<amrex::EBCellFlag const> const& flags) {
    if (m_pending.empty())
      return;
    LBM_TEST_CHECK(cell.fluid.volume > 0.);
    auto arm = m_center;
    for (int d = 0; d < 3; ++d)
      arm[d] = cell.source[d] + cell.fluid.first_moment[d] / cell.fluid.volume -
               m_center[d];
    // Match WallStudy's first incoming state before any failed step.
    double const rho = 1. + 0.0007 * arm[0] - 0.0004 * arm[1] + 0.0003 * arm[2];
    std::array<double, d3q19::ndir> initial{}, post{};
    for (int q = 0; q < d3q19::ndir; ++q)
      initial[q] = (d3q19::weight_numerators[q] / 36.) *
                   (rho + 0.002 * d3q19::cx[q] * d3q19::cy[q]);
    CellCollision<false> collision(initial.data(), d3q19::cx.data(),
                                   d3q19::cy.data(), d3q19::cz.data(),
                                   MolecularRelaxation{0.8}, {}, {}, 0.);
    for (int q = 0; q < d3q19::ndir; ++q) {
      double const weight = d3q19::weight_numerators[q] / 36.;
      post[q] =
          collision.PopulationAfterCollision(initial[q], weight, d3q19::cx[q],
                                             d3q19::cy[q], d3q19::cz[q]) /
          weight;
    }
    for (auto const& row : m_pending) {
      // Reconstruct the actual interval, not just its length. Earlier
      // straight flights can reduce the upper endpoint before impact.
      Cell const direction(d3q19::cx[row.q], d3q19::cy[row.q],
                           d3q19::cz[row.q]);
      auto here = row.fine;
      double upper = view.TraceWeights(here)[row.corner];
      for (int step = 0; step < row.step; ++step) {
        auto const next = here + direction;
        LBM_TEST_CHECK(flags(here).isConnected(direction) &&
                       flags(next).isConnected(-direction));
        here = next;
        upper = std::min(upper, view.TraceWeights(here)[row.corner]);
      }
      auto const there = here + direction;
      double const lower = flags(here).isConnected(direction) &&
                                   flags(there).isConnected(-direction)
                               ? view.TraceWeights(there)[row.corner]
                               : 0.;
      LBM_TEST_CHECK(Key(here) == row.cell && lower < upper &&
                     (upper - lower) / (m_steps * m_steps * m_steps) ==
                         row.volume);
      std::cout << "slot " << row.cell << " " << row.step << " " << row.corner
                << " " << row.q << " " << row.cuts << " " << row.volume << " "
                << post[row.q] << ' ' << lower << ' ' << upper << '\n';
    }
    m_pending.clear();
  }
};
} // namespace lbm3d::tests
#endif
