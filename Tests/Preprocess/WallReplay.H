#ifndef LBM3D_TESTS_WALL_REPLAY_H_
#define LBM3D_TESTS_WALL_REPLAY_H_

#include "TestCheck.H"
#include "WallBalance.H"
#include "WallSampling.H"
#include <Collision.H>
#include <EbTransportData.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_MultiCutFab.H>
#include <AMReX_MultiFab.H>
#include <AMReX_LUSolver.H>
#include <AMReX_ParmParse.H>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <limits>
#include <string>
#include <vector>

namespace lbm3d::tests {

// Tiny serial, canonical-direction CPU reference. Trace immutable geometry
// once. Keep individual paths here to check every intermediate population.
class WallReplay {
  using Point = case_io::Point3;
  using Cell = case_io::CellIndex;
  using Field = std::array<double, d3q19::ndir>;
  static constexpr int size = 12;
  static constexpr int cells = size * size * size;
  static constexpr double tau = 0.8;
  static int Index(Cell const& cell) {
    int index = 0;
    for (int value : cell)
      index = index * size + (value + size) % size;
    return index;
  }
  static Cell Key(amrex::IntVect const& cell) {
    return {cell[0], cell[1], cell[2]};
  }
  static Point Direction(int q) {
    return {double(d3q19::cx[q]), double(d3q19::cy[q]), double(d3q19::cz[q])};
  }
  static double Weight(int q) { return d3q19::weight_numerators[q] / 36.; }
  static double Dot(Point const& a, Point const& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }
  static Point Cross(Point const& a, Point const& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]};
  }
  struct Facet {
    Point normal{}, center{};
    double area = 0;
    std::map<int, int> columns;
  };
  struct Contact {
    Point arm;
    int first, second;
    double change;
  };
  struct Path {
    int source, target, q, hits;
    double volume;
    Point departure, arrival;
  };
  struct Column {
    Point normal{}, first{};
    double volume = 0, change = 0, correction = 0, lower = 0;
  };
  struct Group {
    std::vector<int> indices;
    std::vector<WallColumn> rows;
  };
  std::map<Cell, Facet> m_facets;
  std::map<Cell, Group> m_groups;
  std::vector<Column> m_columns;
  std::vector<Contact> m_contacts;
  std::vector<Path> m_paths;
  std::vector<case_io::EbTransportCell> m_geometry;
  std::vector<case_io::WallSpin> m_reverse;
  int m_steps = 0;
  Point m_center{}, m_axis{};
  bool m_corner = false;
  bool m_shear = false;
  int m_coupled_steps = 0;
  std::vector<WallSample> m_samples;
  long m_active = 0;
  double m_balance_error = 0.;
  static constexpr double correction_limit = 0.25;
  static constexpr double population_floor = 1.e-5;

  int Link(Facet& facet, int direction, Point const& arm, double volume) {
    auto [it, created] =
        facet.columns.try_emplace(direction, int(m_columns.size()));
    if (created)
      m_columns.push_back({facet.normal});
    auto& column = m_columns[it->second];
    column.volume += volume;
    for (int d = 0; d < 3; ++d)
      column.first[d] += volume * arm[d];
    return it->second;
  }

  void Prepare() {
    for (auto const& [cell, facet] : m_facets) {
      if (facet.columns.empty())
        continue;
      // Geometry-only cut, width four transport cells, offset two.
      Cell patch{};
      for (int d = 0; d < 3; ++d)
        patch[d] = (cell[d] + 2 * m_steps) / (4 * m_steps);
      auto& group = m_groups[patch];
      bool first = true;
      for (auto [q, index] : facet.columns) {
        auto const& column = m_columns[index];
        Point const direction = Direction(q);
        Point arm{};
        for (int d = 0; d < 3; ++d)
          arm[d] = column.first[d] / column.volume + m_center[d] - 4 * patch[d];
        auto const torque = Cross(arm, direction);
        double const weight = column.volume * Weight(q);
        group.rows.push_back({{direction[0], direction[1], direction[2],
                               torque[0], torque[1], torque[2]},
                              weight,
                              weight,
                              0,
                              first});
        group.indices.push_back(index);
        first = false;
      }
    }
  }

  static double Density(Point const& point) {
    return 1. + 0.0007 * point[0] - 0.0004 * point[1] + 0.0003 * point[2];
  }
  static Point WallVelocity(Point const& arm, Point const& normal,
                            Point const& axis, double omega) {
    auto velocity = Cross(axis, arm);
    double const normal_speed = Dot(velocity, normal);
    for (int d = 0; d < 3; ++d)
      velocity[d] = omega * (velocity[d] - normal_speed * normal[d]);
    return velocity;
  }
  static double MovingChange(Point const& arm, Point const& normal,
                             Point const& axis, Point const& direction,
                             double omega, double density) {
    auto const velocity = WallVelocity(arm, normal, axis, omega);
    double const projection = Dot(velocity, direction);
    return -density * projection *
           (6. + 9. * (projection * projection - Dot(velocity, velocity)));
  }

  void Correct(double omega, std::vector<double> const& rho,
               std::vector<Field> const& post, bool linear) {
    for (auto& column : m_columns) {
      column.change = 0;
      column.lower = -correction_limit;
    }
    std::size_t cursor = 0;
    for (auto const& path : m_paths) {
      auto const direction = Direction(path.q);
      double prefix = post[path.source][path.q] / Weight(path.q);
      if (linear)
        prefix += Density(path.departure) - rho[path.source];
      double bound = -correction_limit;
      for (int hit = 0; hit < path.hits; ++hit) {
        auto& event = m_contacts[cursor++];
        double const density = linear ? Density(event.arm) : rho[path.source];
        auto increment = [&](int slot) {
          auto& column = m_columns[slot];
          double const delta =
              MovingChange(event.arm, column.normal, m_axis, direction,
                           hit % 2 ? -omega : omega, density);
          column.change += path.volume * (event.second < 0 ? 1. : 0.5) * delta;
          return delta;
        };
        event.change = increment(event.first);
        if (event.second >= 0)
          event.change = 0.5 * (event.change + increment(event.second));
        prefix += event.change;
        // If every increment is at least this bound, every prefix
        // remains positive. Both halves of a split use the same bound.
        bound = std::max(bound, (population_floor - prefix) / (hit + 1));
      }
      for (auto i = cursor - path.hits; i < cursor; ++i) {
        auto const& event = m_contacts[i];
        for (int slot : {event.first, event.second})
          if (slot >= 0)
            m_columns[slot].lower = std::max(m_columns[slot].lower, bound);
      }
    }
    BalanceResult result;
    std::vector<double> corrections;
    for (auto& [patch, group] : m_groups) {
      for (std::size_t i = 0; i < group.rows.size(); ++i) {
        auto const& column = m_columns[group.indices[i]];
        group.rows[i].change =
            group.rows[i].weight * column.change / column.volume;
      }
      std::vector<double> fixed(group.rows.size(),
                                std::numeric_limits<double>::quiet_NaN());
      while (true) {
        result.Check(group.rows, &corrections, &fixed);
        LBM_TEST_CHECK(!result.incompatible);
        double worst = 0, limit = 0;
        std::size_t selected = 0;
        for (std::size_t i = 0; i < group.rows.size(); ++i) {
          if (std::isfinite(fixed[i]))
            continue;
          double const lower = m_columns[group.indices[i]].lower;
          LBM_TEST_CHECK(lower <= correction_limit);
          double const value = corrections[i] / group.rows[i].weight;
          double const candidate = std::clamp(value, lower, correction_limit);
          if (std::abs(candidate - value) > worst) {
            worst = std::abs(candidate - value);
            selected = i;
            limit = candidate;
          }
        }
        if (worst == 0)
          break;
        fixed[selected] = limit * group.rows[selected].weight;
        ++m_active;
      }
      for (std::size_t i = 0; i < group.rows.size(); ++i)
        m_columns[group.indices[i]].correction =
            corrections[i] / group.rows[i].weight;
    }
    m_balance_error = std::max(
        {m_balance_error, result.max_mass_residual, result.max_residual});
    LBM_TEST_CHECK(result.max_mass_residual < 1.e-10 &&
                   result.max_residual < 1.e-10);
  }

  struct Ledger {
    Point force{}, torque{};
    void Add(Point const& arm, Point const& direction, double amount) {
      Point const moment = Cross(arm, direction);
      for (int d = 0; d < 3; ++d) {
        force[d] += amount * direction[d];
        torque[d] += amount * moment[d];
      }
    }
    double Error(Ledger const& other) const {
      double error = 0;
      for (int d = 0; d < 3; ++d)
        error = std::max({error, std::abs(force[d] - other.force[d]),
                          std::abs(torque[d] - other.torque[d])});
      return error;
    }
  };

  template <class Visit>
  static void WithSpinStencil(case_io::EbTransportCell const& cell,
                              std::vector<Point> const& centers, Visit visit) {
    std::vector<std::pair<int, double>> stencil;
    Point mean{};
    double total = 0;
    for (auto const& direction : cell.directions) {
      for (auto const& route : direction.routes) {
        if (route.reflections)
          continue;
        int const neighbor = Index(route.target);
        double const volume = route.departure.volume;
        stencil.emplace_back(neighbor, volume);
        total += volume;
        for (int d = 0; d < 3; ++d)
          mean[d] += volume * centers[neighbor][d];
      }
    }
    LBM_TEST_CHECK(total > 0);
    for (double& value : mean)
      value /= total;
    amrex::Array2D<double, 0, 2, 0, 2, amrex::Order::C> inertia{};
    auto radius = [&](int neighbor) {
      Point point{};
      for (int d = 0; d < 3; ++d)
        point[d] = centers[neighbor][d] - mean[d];
      return point;
    };
    for (auto [neighbor, volume] : stencil) {
      auto const arm = radius(neighbor);
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
          inertia(i, j) +=
              volume * ((i == j ? Dot(arm, arm) : 0.) - arm[i] * arm[j]);
    }
    amrex::LUSolver<3, double> const solve(inertia);
    visit(stencil, radius, solve);
  }

  // Restore angular momentum lost in cell averaging. A
  // volume-weighted couple on directly connected fluid cells has zero
  // net momentum. Its minimum-norm solution is a local rigid rotation.
  void RestoreSpin(std::vector<Point> const& centers,
                   std::vector<Point> const& spin, std::vector<Field>& next,
                   Point& projection, double& error, double& peak) const {
    std::vector<Point> transfer(cells);
    for (auto const& cell : m_geometry) {
      int const index = Index(cell.source);
      auto const& required = spin[index];
      if (Dot(required, required) == 0.)
        continue;
      WithSpinStencil(
          cell, centers,
          [&](auto const& stencil, auto const& radius, auto const& solve) {
            Point rotation{};
            solve(rotation.data(), required.data());
            for (auto [neighbor, volume] : stencil) {
              auto const impulse = Cross(rotation, radius(neighbor));
              for (int d = 0; d < 3; ++d)
                transfer[neighbor][d] += volume * impulse[d];
            }
          });
    }
    Ledger restored, expected;
    for (int index = 0; index < cells; ++index) {
      for (int d = 0; d < 3; ++d)
        expected.torque[d] += spin[index][d];
      if (Dot(transfer[index], transfer[index]) == 0)
        continue;
      double mass_change = 0;
      for (int q = 1; q < d3q19::ndir; ++q) {
        auto const direction = Direction(q);
        double const delta = 3. * Weight(q) * Dot(transfer[index], direction);
        double& mass = next[index][q];
        LBM_TEST_CHECK(mass > 0 && mass + delta > 0 && std::isfinite(delta));
        peak = std::max(peak, std::abs(delta / mass));
        mass += delta;
        mass_change += delta;
        restored.Add(centers[index], direction, delta);
      }
      LBM_TEST_CHECK(std::abs(mass_change) < 1.e-13);
    }
    error = std::max(error, expected.Error(restored));
    for (int d = 0; d < 3; ++d)
      projection[d] -= expected.torque[d];
  }

  void Simulate(double omega, int iterations) {
    m_active = 0;
    m_balance_error = 0;
    std::vector<Point> centers(cells);
    double spin_error = 0, spin_peak = 0;
    double max_control = 0, max_projection = 0, peak_ma = 0;
    std::vector<Field> state(cells), post(cells), next(cells);
    std::vector<double> rho(cells);
    double max_correction = 0, min_population = 1, max_error = 0, max_drift = 0,
           max_noneq = 0;
    long repeated = 0;
    for (auto const& path : m_paths)
      repeated += path.hits > 1;
    for (auto const& cell : m_geometry) {
      if (cell.fluid.volume == 0)
        continue;
      Point centroid{};
      for (int d = 0; d < 3; ++d)
        centroid[d] = cell.source[d] +
                      cell.fluid.first_moment[d] / cell.fluid.volume -
                      m_center[d];
      centers[Index(cell.source)] = centroid;
      for (int q = 0; q < d3q19::ndir; ++q) {
        auto const c = Direction(q);
        // Pure xy shear perturbation has zero mass and momentum.
        state[Index(cell.source)][q] =
            Weight(q) * (Density(centroid) + 0.002 * c[0] * c[1]);
      }
    }
    double relative_force = 0, relative_torque = 0, final_torque = 0;
    for (int iteration = 0; iteration < iterations; ++iteration) {
      double initial_mass = 0;
      Ledger control;
      Point projection{};
      std::vector<Point> spin(cells);
      // Correct the first-step quadrature of the imposed density gradient.
      // Constant populations already satisfy EB2 source moment closure.
      auto account_source = [&](int index, Point position, Point velocity,
                                double mass) {
        for (int d = 0; d < 3; ++d)
          position[d] = centers[index][d] - position[d];
        auto const residual = Cross(position, velocity);
        for (int d = 0; d < 3; ++d) {
          spin[index][d] += mass * residual[d];
          projection[d] += mass * residual[d];
        }
      };
      // Whole periodic box. Separate the lattice wrap from loss of
      // intra-cell angular momentum on averaging at the target centroid.
      auto account_arrival = [&](Cell const& unwrapped, Point const& position,
                                 Point const& velocity, double mass) {
        auto const& centroid = centers[Index(unwrapped)];
        Point wrap{}, offset{};
        for (int d = 0; d < 3; ++d) {
          wrap[d] =
              unwrapped[d] < 0 ? -size : (unwrapped[d] >= size ? size : 0);
          offset[d] = position[d] - centroid[d] - wrap[d];
        }
        auto const periodic = Cross(wrap, velocity);
        auto const internal = Cross(offset, velocity);
        for (int d = 0; d < 3; ++d) {
          control.torque[d] -= mass * periodic[d];
          projection[d] += mass * internal[d];
          spin[Index(unwrapped)][d] += mass * internal[d];
        }
      };
      std::fill(next.begin(), next.end(), Field{});
      for (auto const& cell : m_geometry) {
        if (cell.fluid.volume == 0)
          continue;
        int const source = Index(cell.source);
        auto const& incoming = state[source];
        auto const moments =
            ComputeMoments(incoming.data(), d3q19::cx, d3q19::cy, d3q19::cz);
        rho[source] = moments.rho;
        Point const local{moments.ux, moments.uy, moments.uz};
        peak_ma = std::max(peak_ma, std::sqrt(3 * Dot(local, local)));
        initial_mass += cell.fluid.volume * moments.rho;
        CellCollision<false> collision(incoming.data(), d3q19::cx.data(),
                                       d3q19::cy.data(), d3q19::cz.data(),
                                       MolecularRelaxation{tau}, {}, {}, 0.);
        for (int q = 0; q < d3q19::ndir; ++q) {
          auto const c = Direction(q);
          double const value = collision.PopulationAfterCollision(
              incoming[q], Weight(q), c[0], c[1], c[2]);
          LBM_TEST_CHECK(std::isfinite(value) && value > 0);
          post[source][q] = value;
          control.Add(centers[source], c, cell.fluid.volume * incoming[q]);
          max_noneq =
              std::max(max_noneq,
                       std::abs(value - Equilibrium(Weight(q), c[0], c[1], c[2],
                                                    moments.rho, moments.ux,
                                                    moments.uy, moments.uz)));
          for (auto const& route : cell.directions[q].routes) {
            if (route.reflections)
              continue;
            double mass = value * route.departure.volume;
            if (iteration == 0) {
              auto point = route.departure.first_moment;
              for (int d = 0; d < 3; ++d)
                point[d] = point[d] / route.departure.volume + cell.source[d] -
                           m_center[d];
              double const gradient_mass = Weight(q) *
                                           (Density(point) - rho[source]) *
                                           route.departure.volume;
              mass += gradient_mass;
              account_source(source, point, c, gradient_mass);
            }
            next[Index(route.target)][q] += mass;
            Point arrival{};
            for (int d = 0; d < 3; ++d)
              arrival[d] = route.target[d] - m_center[d] +
                           route.arrival.first_moment[d] / route.arrival.volume;
            account_arrival(route.target, arrival, c, mass);
          }
        }
      }
      Correct(omega, rho, post, iteration == 0);
      Ledger wall, endpoints, raw, relative_gap;
      std::size_t cursor = 0;
      for (auto const& path : m_paths) {
        int const q = path.q;
        double const weight = Weight(q);
        double population = post[path.source][q] / weight;
        if (iteration == 0)
          population += Density(path.departure) - rho[path.source];
        double const initial = population;
        double const scale = weight * path.volume;
        if (iteration == 0)
          account_source(path.source, path.departure, Direction(q),
                         scale * (Density(path.departure) - rho[path.source]));
        double original = initial;
        for (int hit = 0; hit < path.hits; ++hit) {
          auto const& event = m_contacts[cursor++];
          auto const direction = Direction(hit % 2 ? d3q19::opposite[q] : q);
          double correction = m_columns[event.first].correction;
          if (event.second >= 0)
            correction =
                0.5 * (correction + m_columns[event.second].correction);
          max_correction = std::max(max_correction, std::abs(correction));
          double const updated = population + event.change + correction;
          min_population = std::min(min_population, updated);
          LBM_TEST_CHECK(std::isfinite(updated) && updated > 0);
          wall.Add(event.arm, direction, scale * (population + updated));
          // Relative minus absolute exchange for each weighted facet.
          for (int slot : {event.first, event.second}) {
            if (slot < 0)
              continue;
            auto const& column = m_columns[slot];
            auto const velocity =
                WallVelocity(event.arm, column.normal, m_axis, omega);
            auto const delta = MovingChange(
                event.arm, column.normal, m_axis, direction, omega,
                iteration == 0 ? Density(event.arm) : rho[path.source]);
            relative_gap.Add(event.arm, velocity,
                             scale * (event.second < 0 ? 1. : 0.5) *
                                 (delta + column.correction));
          }
          raw.Add(event.arm, direction, scale * (2 * original + event.change));
          original += event.change;
          population = updated;
        }
        int const out = path.hits % 2 ? d3q19::opposite[q] : q;
        endpoints.Add(path.departure, Direction(q), scale * initial);
        endpoints.Add(path.arrival, Direction(out), -scale * population);
        // All reflected paths stay inside this fixture's periodic box.
        auto const offset = Cross(path.arrival, Direction(out));
        auto const averaged = Cross(centers[path.target], Direction(out));
        for (int d = 0; d < 3; ++d)
          projection[d] += scale * population * (offset[d] - averaged[d]);
        for (int d = 0; d < 3; ++d)
          spin[path.target][d] +=
              scale * population * (offset[d] - averaged[d]);
        next[path.target][out] += scale * population;
      }
      max_error = std::max({max_error, wall.Error(endpoints), wall.Error(raw)});
      for (int d = 0; d < 3; ++d) {
        relative_force =
            std::max(relative_force, std::abs(relative_gap.force[d]));
        relative_torque =
            std::max(relative_torque, std::abs(relative_gap.torque[d]));
      }
      RestoreSpin(centers, spin, next, projection, spin_error, spin_peak);
      final_torque = Dot(wall.torque, m_axis);
      {
        double final_mass = 0;
        for (auto const& cell : m_geometry) {
          if (cell.fluid.volume == 0)
            continue;
          int const index = Index(cell.source);
          for (int q = 0; q < d3q19::ndir; ++q) {
            double const mass = next[index][q];
            LBM_TEST_CHECK(std::isfinite(mass) && mass > 0);
            final_mass += mass;
            control.Add(centers[index], Direction(q), -mass);
            state[index][q] = mass / cell.fluid.volume;
          }
        }
        max_control = std::max(max_control, control.Error(wall));
        for (double value : projection)
          max_projection = std::max(max_projection, std::abs(value));
        max_drift = std::max(max_drift, std::abs(final_mass - initial_mass) /
                                            initial_mass);
      }
    }
    std::cout << std::setprecision(16) << "replay omega=" << omega
              << " iterations=" << iterations << " groups=" << m_groups.size()
              << " active=" << m_active << " repeated=" << repeated
              << " correction=" << max_correction
              << " minimum=" << min_population << " ledger=" << max_error
              << " mass=" << max_drift << " noneq=" << max_noneq
              << " balance=" << m_balance_error << " control=" << max_control
              << " projection=" << max_projection << " peak_ma=" << peak_ma
              << " spin_error=" << spin_error << " spin_peak=" << spin_peak
              << " relative_force=" << relative_force
              << " relative_torque=" << relative_torque
              << " torque=" << final_torque << '\n';
    LBM_TEST_CHECK(max_projection < 1.e-10 && spin_error < 1.e-10 &&
                   max_control < 1.e-10 && peak_ma < 0.3 &&
                   min_population >= population_floor * 0.999999 &&
                   max_correction <= correction_limit + 1.e-12);
    LBM_TEST_CHECK(max_error < 1.e-10 && max_drift < 1.e-11 && max_noneq > 0.);
  }

public:
  void Add(case_io::EbTransportCell cell, case_io::WallSpin reverse) {
    if (!reverse.deposits.empty())
      m_reverse.push_back(std::move(reverse));
    m_geometry.push_back(std::move(cell));
  }

  void Build(amrex::EBFArrayBoxFactory const& factory, int steps,
             std::string const& shape, Point center, bool shear,
             int coupled_steps) {
    m_coupled_steps = coupled_steps;
    m_shear = shear;
    LBM_TEST_CHECK(amrex::ParallelDescriptor::NProcs() == 1);
    m_steps = steps;
    LBM_TEST_CHECK(shape == "sphere" || shape == "corner");
    m_corner = shape == "corner";
    m_center = m_corner ? Point{6., 6., 6.} : center;
    m_axis = m_corner ? Point{0., 0., 1.} : Point{1., 0., 0.};
    amrex::Box const domain(amrex::IntVect(0),
                            amrex::IntVect(size * steps - 1));
    amrex::BoxArray const patches(domain);
    std::map<Cell, WallSample> samples;
    for (amrex::MFIter tile(factory.getVolFrac()); tile.isValid(); ++tile) {
      for (amrex::BoxIterator it(tile.validbox()); it.ok(); ++it) {
        if (!factory.getMultiEBCellFlagFab()[tile](it()).isSingleValued())
          continue;
        auto& facet = m_facets[Key(it())];
        facet.area = factory.getBndryArea()[tile](it(), 0) / (steps * steps);
        for (int d = 0; d < 3; ++d) {
          facet.normal[d] = factory.getBndryNormal()[tile](it(), d);
          facet.center[d] =
              (it()[d] + 0.5 + factory.getBndryCent()[tile](it(), d)) / steps -
              m_center[d];
        }
        if (coupled_steps) {
          Point origin{}, normal{};
          for (int d = 0; d < 3; ++d) {
            origin[d] =
                (it()[d] + 0.5 + factory.getBndryCent()[tile](it(), d)) / steps;
            normal[d] = -facet.normal[d];
          }
          WallSampling builder(factory, tile, steps, domain, patches);
          auto const row = builder.Build(it(), origin, normal);
          if (!row.count) {
            std::cerr << "Unsupported facet " << it() << std::endl;
            amrex::Abort("Missing visible sampling support. Refine the corner "
                         "or extend the finest patch.");
          }
          samples.emplace(Key(it()), row);
        }
      }
    }
    if (coupled_steps)
      for (auto const& entry : m_facets)
        m_samples.push_back(samples.at(entry.first));
  }

  void Trace(int q, amrex::IntVect const& fine, amrex::IntVect const& end,
             Point const& start, double volume, int hits,
             std::array<int, 8> const& offsets) {
    auto const source = amrex::coarsen(fine, m_steps);
    Point departure{};
    for (int d = 0; d < 3; ++d)
      departure[d] = source[d] + start[d] / m_steps - m_center[d];
    Point arrival = departure;
    for (int d = 0; d < 3; ++d) {
      arrival[d] += double(end[d] - fine[d]) / m_steps;
      LBM_TEST_CHECK(end[d] >= 0 && end[d] < size * m_steps);
    }
    m_paths.push_back({Index(Key(source)),
                       Index(Key(amrex::coarsen(end, m_steps))), q, hits,
                       volume, departure, arrival});
    amrex::IntVect const direction(d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]);
    // A change at any hit reaches the end along the final velocity.
    // Its angular lever is invariant under shifts along this same line.
    int const slot = hits % 2 ? q : d3q19::opposite[q];
    for (int hit = 0; hit < hits; ++hit) {
      int const sign = hit % 2 ? -1 : 1;
      auto const here = fine + direction * offsets[hit];
      auto const there = here + direction * sign;
      auto first = m_facets.find(Key(here)), second = m_facets.find(Key(there));
      if (first == m_facets.end())
        std::swap(first, second);
      LBM_TEST_CHECK(first != m_facets.end());
      Point arm = departure;
      for (int d = 0; d < 3; ++d)
        arm[d] += (offsets[hit] + 0.5 * sign) * direction[d] / m_steps;
      bool const split = second != m_facets.end();
      // Shear uses the incident link at each contact, including return hits.
      int const incident = hit % 2 ? d3q19::opposite[q] : q;
      int const column = m_shear ? incident : slot;
      int const left =
          Link(first->second, column, arm, split ? volume / 2 : volume);
      int const right =
          split ? Link(second->second, column, arm, volume / 2) : -1;
      m_contacts.push_back({arm, left, right, 0});
    }
  }

  struct Kinematics;
  void Study(double omega, int iterations, double boundary,
             std::vector<unsigned char> const& inside) const;

  struct Positivity;
  struct Reconstruction;
  struct CoupledFlow;
  struct ShearView;
  void CheckShear(bool gradient, double initial_speed);

  void Run() {
    if (m_shear) {
      amrex::ParmParse params("test");
      bool gradient = false;
      double initial_speed = 0.003;
      params.query("gradient", gradient);
      params.query("speed", initial_speed);
      LBM_TEST_CHECK(!gradient || m_coupled_steps > 0);
      CheckShear(gradient, initial_speed);
      return;
    }
    Prepare();
    for (double omega : {0., 0.005, -0.005, 0.03, -0.03})
      Simulate(m_corner ? omega / 2 : omega, 10);
  }
};
} // namespace lbm3d::tests
#endif
