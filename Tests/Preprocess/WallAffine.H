#ifndef LBM3D_TESTS_WALL_AFFINE_H_
#define LBM3D_TESTS_WALL_AFFINE_H_

#include "EbTransport.H"
#include "TestCheck.H"
#include <Collision.H>
#include <AMReX_BoxIterator.H>
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <tuple>

namespace lbm3d::tests {

// Independent event sums for the one-step planar Couette experiment.
// One source at a time. Keep only routes ending in the interior test box.
class WallAffine {
  using Point = case_io::Point3;
  using Index = case_io::CellIndex;
  using Key = std::tuple<int, Index, int>;
  struct Contact {
    double volume = 0, distance = 0;
    double low = 0, high = 0;
  };
  std::map<Key, Contact> m_pending;
  Point m_origin{}, m_normal{};
  int m_steps = 0;
  std::map<Index, Point> m_change, m_flux;
  long m_multiple = 0, m_interior_multiple = 0;
  int m_max_hits = 0;
  double m_prefix = 0, m_identity = 0;

  bool Inside(amrex::IntVect const& x) const {
    return x.min() >= 4 * m_steps && x.max() < 8 * m_steps;
  }

  double TangentNorm(Point value) const {
    double const projection = Dot(value, m_normal);
    for (int d = 0; d < 3; ++d)
      value[d] -= projection * m_normal[d];
    return std::sqrt(Dot(value, value));
  }

  static bool Interior(Index const& cell, int margin) {
    return std::all_of(cell.begin(), cell.end(),
                       [=](int x) { return x >= margin && x < 12 - margin; });
  }

  static void WriteIndex(Index const& cell) {
    for (int x : cell)
      std::cout << ' ' << x;
  }

  static double Dot(Point const& a, Point const& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }

  // Validate the linearized collision used by the Python route calculation
  // against the actual BGK kernel. Centered differences at two amplitudes
  // remove the cubic equilibrium contribution.
  double CollisionError() const {
    double error = 0;
    for (int axis : {1, 2}) {
      Point tangent{};
      for (int d = 0; d < 3; ++d)
        tangent[d] = (d == axis ? 1. : 0.) - m_normal[axis] * m_normal[d];
      std::array<double, 19> speed{}, shear{};
      for (int q = 0; q < 19; ++q) {
        Point const c{double(d3q19::cx[q]), double(d3q19::cy[q]),
                      double(d3q19::cz[q])};
        speed[q] = 1.25 * Dot(c, tangent);
        shear[q] = Dot(c, tangent) * Dot(c, m_normal);
      }
      for (double tau : {0.8, 1., 1.3}) {
        std::array<double, 19> slope{};
        for (double eps : {-0.002, -0.001, 0.001, 0.002}) {
          std::array<double, 19> f{};
          for (int q = 0; q < 19; ++q)
            f[q] = (d3q19::weight_numerators[q] / 36.) *
                   (1. + 3. * eps * (speed[q] - tau * shear[q]));
          CellCollision<false> collision(f.data(), d3q19::cx.data(),
                                         d3q19::cy.data(), d3q19::cz.data(),
                                         MolecularRelaxation{tau}, {}, {}, 0.);
          for (int q = 0; q < 19; ++q) {
            double const w = d3q19::weight_numerators[q] / 36.;
            double const post = collision.PopulationAfterCollision(
                f[q], w, d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]);
            LBM_TEST_CHECK(f[q] > 0 && post > 0);
            slope[q] += (std::abs(eps) == 0.001 ? 4. : -1.) * (post / w - 1.) /
                        (6. * eps);
          }
        }
        for (int q = 0; q < 19; ++q)
          error = std::max(
              error,
              std::abs(slope[q] - 3. * (speed[q] - (tau - 1.) * shear[q])));
      }
    }
    return error;
  }

public:
  void Initialize(int steps, double shift, bool oblique) {
    LBM_TEST_CHECK(amrex::ParallelDescriptor::NProcs() == 1);
    m_steps = steps;
    m_origin = {6.25 + shift, 6., 6.};
    m_normal = oblique ? Point{4., 2., -1.} : Point{1., 0., 0.};
    double const length = std::sqrt(Dot(m_normal, m_normal));
    for (auto& component : m_normal)
      component /= length;
    double const error = CollisionError();
    LBM_TEST_CHECK(error < 1.e-10);
    std::cout << std::setprecision(17) << "affine_bgk " << error << '\n';
    for (int q = 0; q < 19; ++q)
      std::cout << "affine_q " << q << " " << d3q19::cx[q] << " "
                << d3q19::cy[q] << " " << d3q19::cz[q] << " "
                << d3q19::weight_numerators[q] << '\n';
  }

  void Trace(int q, amrex::IntVect const& fine, amrex::IntVect const& end,
             Point const& start, double volume, int hits,
             std::array<int, 8> const& offsets) {
    auto const cell = amrex::coarsen(end, m_steps);
    Index const target{cell[0], cell[1], cell[2]};
    // Boundary paths can exhibit multiple reflections. Test their
    // prefix and endpoint identity separately from complete target rows.
    m_max_hits = std::max(m_max_hits, hits);
    m_multiple += hits > 1;
    m_interior_multiple += hits > 1 && Interior(target, 1);
    Contact outside{};
    auto& contact =
        Interior(target, 4) ? m_pending[{q, target, hits}] : outside;
    auto const lower = amrex::coarsen(fine, m_steps) * m_steps;
    Point relative{};
    for (int d = 0; d < 3; ++d)
      relative[d] = (lower[d] + start[d]) / m_steps - m_origin[d];
    double const departure = Dot(relative, m_normal);
    Point const c{double(d3q19::cx[q]), double(d3q19::cy[q]),
                  double(d3q19::cz[q])};
    double const projection = Dot(c, m_normal);
    double sum = 0;
    auto include = [&](double value) {
      m_prefix = std::max(m_prefix, std::abs(value));
      contact.low = std::min(contact.low, value);
      contact.high = std::max(contact.high, value);
    };
    include(departure);
    for (int j = 0; j < hits; ++j) {
      int const sign = j % 2 ? -1 : 1;
      // The offsets are signed displacements, not elapsed times.
      double const h =
          departure + (offsets[j] + 0.5 * sign) * projection / m_steps;
      auto const here =
          fine +
          amrex::IntVect(d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]) * offsets[j];
      if (Inside(here)) {
        auto& change = m_change[{here[0], here[1], here[2]}];
        for (int d = 0; d < 3; ++d)
          change[d] -= 6. * volume * (d3q19::weight_numerators[q] / 36.) *
                       sign * h * c[d];
      }
      sum += sign * h;
      include(departure - 2. * sum);
    }
    Point arrival{};
    for (int d = 0; d < 3; ++d)
      arrival[d] = relative[d] + double(end[d] - fine[d]) / m_steps;
    m_identity = std::max(
        m_identity, std::abs(departure + projection - 2. * sum -
                             (hits % 2 ? -1. : 1.) * Dot(arrival, m_normal)));
    contact.volume += volume;
    contact.distance += volume * sum;
  }

  // The shear correction changes the local reflected mass. Independently
  // integrate the open-link reference flux for every tangent direction.
  void OpenFlux(preprocess::EbTransportView const& view, amrex::Box const& box,
                amrex::Array4<amrex::EBCellFlag const> const& flags) {
    for (amrex::BoxIterator it(box); it.ok(); ++it) {
      auto const x = it();
      if (!Inside(x) || flags(x).isCovered())
        continue;
      auto& flux = m_flux[{x[0], x[1], x[2]}];
      auto const local = view.TraceWeights(x);
      for (int q = 1; q < 19; ++q) {
        amrex::IntVect const c(d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]);
        auto const next = x + c;
        if (!flags(x).isConnected(c) || !flags(next).isConnected(-c))
          continue;
        auto const other = view.TraceWeights(next);
        for (int corner = 0; corner < 8; ++corner) {
          double const pass = std::min(local[corner], other[corner]);
          Point arm{};
          for (int d = 0; d < 3; ++d)
            arm[d] = (x[d] + ((corner >> d) & 1) + 0.5 * c[d]) / m_steps -
                     m_origin[d];
          double const amount = pass * (d3q19::weight_numerators[q] / 6.) *
                                Dot(arm, m_normal) / (m_steps * m_steps);
          for (int d = 0; d < 3; ++d)
            flux[d] += amount * c[d];
        }
      }
    }
  }

  void Report() {
    double residual = 0, peak = 0;
    for (auto const& [index, change] : m_change) {
      LBM_TEST_CHECK(m_flux.contains(index));
      peak = std::max(peak, TangentNorm(change));
    }
    for (auto const& [index, flux] : m_flux) {
      auto difference = flux;
      if (m_change.contains(index))
        for (int d = 0; d < 3; ++d)
          difference[d] -= m_change.at(index)[d];
      residual = std::max(residual, TangentNorm(difference));
    }
    LBM_TEST_CHECK(m_identity < 1.e-11 && residual < 1.e-11);
    std::cout << "affine_balance " << m_max_hits << ' ' << m_multiple << ' '
              << m_interior_multiple << ' ' << m_identity << ' ' << m_prefix
              << ' ' << peak << ' ' << residual << '\n';
  }

  void Collect(case_io::EbTransportCell const& cell) {
    if (cell.fluid.volume > 0 && Interior(cell.source, 3)) {
      std::cout << "affine_cell";
      WriteIndex(cell.source);
      std::cout << ' ' << cell.fluid.volume;
      for (double component : cell.fluid.first_moment)
        std::cout << ' ' << component;
      std::cout << '\n';
    }
    for (int q = 0; q < 19; ++q) {
      for (auto const& route : cell.directions[q].routes) {
        if (!Interior(route.target, 4))
          continue;
        Contact contact{};
        if (route.reflections) {
          Key const key{q, route.target, route.reflections};
          contact = m_pending.at(key);
          LBM_TEST_CHECK(std::abs(contact.volume - route.departure.volume) <
                         1.e-12);
          m_pending.erase(key);
        }
        std::cout << "affine_route";
        WriteIndex(cell.source);
        WriteIndex(route.target);
        std::cout << ' ' << q << ' ' << route.outgoing_direction << ' '
                  << route.reflections;
        for (auto const& moment : {route.departure, route.arrival}) {
          std::cout << ' ' << moment.volume;
          for (double component : moment.first_moment)
            std::cout << ' ' << component;
        }
        std::cout << ' ' << contact.distance << ' ' << contact.low << ' '
                  << contact.high << '\n';
      }
    }
    LBM_TEST_CHECK(m_pending.empty());
  }
};
} // namespace lbm3d::tests
#endif
