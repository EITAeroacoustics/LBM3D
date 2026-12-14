#ifndef LBM3D_TESTS_WALL_FLUX_H_
#define LBM3D_TESTS_WALL_FLUX_H_

#include "EbTransport.H"
#include "TestCheck.H"
#include <D3Q19.H>
#include <Equilibrium.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_MultiCutFab.H>
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace lbm3d::tests {

// Compare reflected events from complete paths with open-link fluxes
// reconstructed independently from one fine substep of EB2 connectivity.
class WallFlux {
  using Point = case_io::Point3;
  using Cell = amrex::IntVect;
  struct Balance {
    double raw = 0, projected = 0, variable = 0, flux = 0, reference = 0;
    double variable_flux = 0, variable_reference = 0;
  };
  long double m_boundary = 0, m_half_boundary = 0, m_half_raw = 0;
  std::vector<Balance> m_cells;
  std::vector<Point> m_normals;
  int m_steps = 0, m_size = 0;
  Point m_center{}, m_uniform{};
  double m_omega = 0;
  bool m_plane = false;

  int Index(Cell const& cell) const {
    return (cell[0] * m_size + cell[1]) * m_size + cell[2];
  }
  bool Inside(Cell const& cell) const {
    int const margin = m_plane ? 2 * m_steps : m_steps;
    return cell.min() >= margin && cell.max() < m_size - margin;
  }
  bool Half(Cell const& cell) const {
    return Inside(cell) && cell[1] < m_size / 2;
  }
  static double Density(Point const& arm) {
    return 1. + 0.0007 * arm[0] - 0.0004 * arm[1] + 0.0003 * arm[2];
  }
  static double Dot(Point const& a, Point const& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }
  Point Velocity(Point const& arm) const {
    if (m_plane)
      return m_uniform;
    return {0., -m_omega * arm[2], m_omega * arm[1]};
  }
  static double Difference(Point const& velocity, Cell const& direction) {
    double const s = velocity[0] * direction[0] + velocity[1] * direction[1] +
                     velocity[2] * direction[2];
    return -s * (6. + 9. * (s * s - Dot(velocity, velocity)));
  }
  static double Weight(int q) { return d3q19::weight_numerators[q] / 36.; }

public:
  void Initialize(amrex::EBFArrayBoxFactory const& factory, int steps,
                  std::string const& shape, double shift, double omega) {
    LBM_TEST_CHECK(amrex::ParallelDescriptor::NProcs() == 1);
    m_steps = steps;
    m_size = 12 * steps;
    m_plane = shape != "sphere";
    m_center = {6.1 + shift, 6.2, 5.95};
    m_uniform = shape == "plane" ? Point{0., 0.05, 0.} : Point{0.02, -0.04, 0.};
    m_omega = omega;
    m_cells.resize(m_size * m_size * m_size);
    m_normals.resize(m_cells.size());
    for (amrex::MFIter tile(factory.getVolFrac()); tile.isValid(); ++tile) {
      auto flags = factory.getMultiEBCellFlagFab().const_array(tile);
      for (amrex::BoxIterator it(tile.validbox()); it.ok(); ++it)
        if (flags(it()).isSingleValued())
          for (int d = 0; d < 3; ++d)
            m_normals[Index(it())][d] = factory.getBndryNormal()[tile](it(), d);
    }
  }

  void Hit(Cell const& here, Cell const& there, Point arm, int q,
           double volume) {
    LBM_TEST_CHECK(m_plane || Inside(here));
    if (!Inside(here))
      return;
    Cell const direction(d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]);
    for (int d = 0; d < 3; ++d)
      arm[d] = arm[d] / m_steps - m_center[d];
    auto const velocity = Velocity(arm);
    auto& balance = m_cells[Index(here)];
    double const weight = volume * Weight(q);
    double const raw = weight * Difference(velocity, direction);
    balance.raw += raw;
    if (Half(here))
      m_half_raw += raw;
    balance.variable += raw * Density(arm);
    int count = 0;
    double projected = 0;
    for (auto const& cell : {here, there}) {
      auto const& normal = m_normals[Index(cell)];
      if (Dot(normal, normal) == 0.)
        continue;
      ++count;
      auto tangent = velocity;
      for (int d = 0; d < 3; ++d)
        tangent[d] -= Dot(normal, velocity) * normal[d];
      projected += Difference(tangent, direction);
    }
    LBM_TEST_CHECK(count > 0);
    balance.projected += weight * projected / count;
  }

  void Collect(preprocess::EbTransportView const& view, amrex::Box const& box,
               amrex::Array4<amrex::EBCellFlag const> const& flags) {
    double const factor = 1. / (m_steps * m_steps);
    for (amrex::BoxIterator it(box); it.ok(); ++it) {
      auto const& cell = it();
      if (!Inside(cell) || flags(cell).isCovered())
        continue;
      auto& balance = m_cells[Index(cell)];
      auto const local = view.TraceWeights(cell);
      for (int q = 1; q < d3q19::ndir; ++q) {
        Cell const direction(d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]);
        Cell const next = cell + direction;
        bool const connected = flags(cell).isConnected(direction) &&
                               flags(next).isConnected(-direction);
        auto const other = view.TraceWeights(next);
        for (int corner = 0; corner < 8; ++corner) {
          if (local[corner] == 0.)
            continue;
          double const pass =
              connected ? std::min(local[corner], other[corner]) : 0.;
          Point arm{};
          for (int d = 0; d < 3; ++d)
            arm[d] =
                (cell[d] + ((corner >> d) & 1) + 0.5 * direction[d]) / m_steps -
                m_center[d];
          auto const u = Velocity(arm);
          auto eq = [&](int sign) {
            return Equilibrium(Weight(q), sign * direction[0],
                               sign * direction[1], sign * direction[2], 1.,
                               u[0], u[1], u[2]);
          };
          double const outward = factor * (eq(1) - eq(-1));
          balance.flux += pass * outward;
          balance.reference += local[corner] * outward;
          balance.variable_flux += pass * outward * Density(arm);
          balance.variable_reference += local[corner] * outward * Density(arm);
          if (!Inside(next))
            m_boundary += pass * outward;
          if (Half(cell) && !Half(next))
            m_half_boundary += pass * outward;
        }
      }
    }
  }

  double HalfBoundary() const { return double(m_half_boundary); }

  void Report() const {
    double residual = 0, full = 0, peak = 0, projection = 0, density = 0;
    long double raw = 0, projected = 0, variable = 0, flux = 0;
    double variable_error = 0;
    int active = 0;
    for (auto const& b : m_cells) {
      residual = std::max(residual, std::abs(b.raw - b.flux));
      full = std::max(full, std::abs(b.reference));
      peak = std::max(peak, std::abs(b.raw));
      projection = std::max(projection, std::abs(b.projected - b.flux));
      density = std::max(density, std::abs(b.variable - b.variable_flux));
      variable_error =
          std::max(variable_error, std::abs(b.variable - b.variable_flux +
                                            b.variable_reference));
      raw += b.raw;
      projected += b.projected;
      variable += b.variable;
      flux += b.flux;
      active += std::abs(b.raw) > 1.e-13;
    }
    std::cout << std::setprecision(16) << "flux active=" << active
              << " peak=" << peak << " residual=" << residual
              << " full=" << full << " projection=" << projection
              << " density=" << density << " raw=" << raw
              << " projected=" << projected << " variable=" << variable
              << " outward=" << flux << " boundary=" << m_boundary
              << " half_raw=" << m_half_raw
              << " half_boundary=" << m_half_boundary
              << " variable_error=" << variable_error << '\n';
    LBM_TEST_CHECK(variable_error < 1.e-11 &&
                   std::abs(m_boundary - raw) < 1.e-10 &&
                   std::abs(m_half_raw - m_half_boundary) < 1.e-10);
    LBM_TEST_CHECK(full < 1.e-11 && residual < 1.e-11 &&
                   std::abs(raw - flux) < 1.e-10);
  }
};
} // namespace lbm3d::tests
#endif
