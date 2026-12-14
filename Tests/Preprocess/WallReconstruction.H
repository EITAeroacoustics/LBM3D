#ifndef LBM3D_TESTS_WALL_RECONSTRUCTION_H_
#define LBM3D_TESTS_WALL_RECONSTRUCTION_H_

#include "WallReplay.H"
#include "WallPositivity.H"
#include "PopulationGradientPlan.H"

namespace lbm3d::tests {

// Serial reference for the production route limiter. The extra dense arrays
// belong to the 12^3 test only. Geometry and stencils persist across steps.
struct WallReplay::Reconstruction {
  using GeometryCell = case_io::EbTransportCell;
  struct Route {
    double volume;
    Point centered;
    int target, q;
    bool reflected;
  };
  struct DirectionPlan {
    int source, q;
    std::size_t first, end;
    case_io::EbDirection const* direction;
    Point centroid, origin;
    int bound = -1;
  };
  struct Stencil {
    preprocess::PopulationGradientStencil coefficients;
    std::size_t first, end;
  };
  std::vector<Stencil> stencils;
  std::vector<Route> routes;
  std::vector<DirectionPlan> directions;
  std::vector<std::array<Point, d3q19::ndir>> slopes;
  std::vector<Field> straight, returned;
  struct Deposit {
    int target, q, column;
    double volume;
    Point angular;
  };
  std::vector<Deposit> deposits;
  Ledger odd;
  double affine_error = 0, closure = 0, max_slope = 0, min_limiter = 1;
  int limited = 0;
  double probe_limiter = 1;

  Reconstruction(WallReplay const& replay, bool enabled) {
    if (!enabled)
      return;
    slopes.resize(cells);
    straight.resize(cells);
    returned.resize(cells);
    std::array<GeometryCell const*, cells> lookup{};
    std::vector<Cell> sources;
    for (auto const& cell : replay.m_geometry) {
      lookup[Index(cell.source)] = &cell;
      for (auto const& dir : cell.directions)
        if (Affected(dir)) {
          sources.push_back(cell.source);
          break;
        }
    }
    auto valid = [](Cell const& c) {
      return std::all_of(c.begin(), c.end(),
                         [](int v) { return v >= 0 && v < size; });
    };
    auto moment = [&](Cell const& c) {
      LBM_TEST_CHECK(lookup[Index(c)] != nullptr);
      auto const& fluid = lookup[Index(c)]->fluid;
      preprocess::VolumeMoment m{fluid.volume, {}};
      if (m.volume > 0)
        for (int d = 0; d < 3; ++d)
          m.centroid[d] = c[d] + fluid.first_moment[d] / m.volume;
      return m;
    };
    auto plan = preprocess::BuildPopulationGradientPlan(std::move(sources),
                                                        moment, valid);
    for (auto& stencil : plan) {
      auto const& cell = *lookup[Index(stencil.source_cell)];
      auto const center = moment(cell.source).centroid;
      Point centroid{}, origin{};
      for (int d = 0; d < 3; ++d) {
        centroid[d] = cell.fluid.first_moment[d] / cell.fluid.volume;
        origin[d] = cell.source[d] - replay.m_center[d];
        for (int j = 0; j < 3; ++j) {
          double value = 0;
          for (auto const& n : stencil.neighbors)
            value +=
                n.coefficient[d] * (moment(n.cell).centroid[j] - center[j]);
          LBM_TEST_CHECK(std::isfinite(value));
          affine_error =
              std::max(affine_error, std::abs(value - double(d == j)));
        }
      }
      auto const begin = directions.size();
      for (int q = 1; q < d3q19::ndir; ++q) {
        auto const& dir = cell.directions[q];
        if (!Affected(dir))
          continue;
        auto const first = routes.size();
        for (auto const& r : dir.routes) {
          auto const& m = r.departure;
          Point offset = m.first_moment;
          for (int d = 0; d < 3; ++d)
            offset[d] -= m.volume * centroid[d];
          routes.push_back({m.volume, offset, Index(r.target),
                            r.outgoing_direction, r.reflections != 0});
        }
        directions.push_back({Index(cell.source), q, first, routes.size(), &dir,
                              centroid, origin});
      }
      stencils.push_back({std::move(stencil), begin, directions.size()});
    }
    LBM_TEST_CHECK(!directions.empty() && affine_error < 1.e-11);
    probe_limiter = CheckLimiter();
    LBM_TEST_CHECK(replay.m_steps == 1 || probe_limiter < 1);
  }

  // An increment introduced at ANY hit arrives along the last direction.
  // The lever relative to the receiving fluid centroid supplies only the
  // additional spin. Moving it along this lattice line preserves torque.
  void BuildDeposits(WallReplay const& replay,
                     std::vector<Point> const& centers) {
    using TargetKey = std::array<int, 3>;
    std::map<TargetKey, case_io::TransportMoment> grouped;
    std::size_t cursor = 0;
    for (auto const& path : replay.m_paths) {
      int const q = path.hits % 2 ? d3q19::opposite[path.q] : path.q;
      for (int hit = 0; hit < path.hits; ++hit) {
        auto const& event = replay.m_contacts[cursor++];
        double const volume = path.volume * (event.second < 0 ? 1. : 0.5);
        for (int column : {event.first, event.second}) {
          if (column < 0)
            continue;
          auto& sum = grouped[{path.target, q, column}];
          sum.volume += volume;
          for (int d = 0; d < 3; ++d)
            sum.first_moment[d] +=
                volume * (path.arrival[d] - centers[path.target][d]);
        }
      }
    }
    LBM_TEST_CHECK(cursor == replay.m_contacts.size());
    // Every forward correction must occur once in the reversed EB2
    // stream with the same facet, incident q, mass and angular coefficient.
    if (!replay.m_reverse.empty()) {
      std::set<TargetKey> matched;
      for (auto const& row : replay.m_reverse)
        for (auto const& item : row.deposits) {
          auto const facet = case_io::WallFacetCell(row.center, replay.m_steps,
                                                    std::abs(item.code));
          int const q = d3q19::opposite[item.q];
          int const column =
              replay.m_facets.at(facet).columns.at(item.code < 0 ? q : item.q);
          TargetKey const key{Index(row.center), q, column};
          auto const& sum = grouped.at(key);
          auto const angular = Cross(sum.first_moment, Direction(q));
          for (int d = 0; d < 3; ++d)
            LBM_TEST_CHECK(std::abs(sum.first_moment[d] - item.offset[d]) <
                           1.e-12);
          LBM_TEST_CHECK(matched.insert(key).second &&
                         std::abs(sum.volume - item.volume) < 1.e-12 &&
                         std::abs(std::sqrt(Dot(angular, angular)) -
                                  item.angular_norm) < 1.e-12);
        }
      LBM_TEST_CHECK(matched.size() == grouped.size());
    }
    deposits.reserve(grouped.size());
    for (auto const& [key, m] : grouped) {
      auto const [target, q, column] = key;
      deposits.push_back(
          {target, q, column, m.volume, Cross(m.first_moment, Direction(q))});
    }
  }

  // Apply the precomputed return table without traversing events. Keep the
  // independent full path replay as the oracle for every target and direction.
  void DepositChanges(std::vector<double> const& change,
                      std::vector<Point> const& centers,
                      std::vector<Field>& reflected, std::vector<Point>& spin,
                      Ledger& contact, double& route_error,
                      double& angular_error, double& odd_error, bool compact) {
    auto total = odd;
    std::vector<Point> compact_spin(cells);
    for (auto const& row : deposits) {
      double const increment = change[row.column];
      double const mass = increment * row.volume;
      returned[row.target][row.q] += mass;
      total.Add(centers[row.target], Direction(row.q), mass);
      for (int d = 0; d < 3; ++d)
        compact_spin[row.target][d] += increment * row.angular[d];
    }
    for (int i = 0; i < cells; ++i) {
      for (int d = 0; d < 3; ++d) {
        LBM_TEST_CHECK(std::isfinite(compact_spin[i][d]));
        total.torque[d] += compact_spin[i][d];
        if (!compact)
          angular_error = std::max(angular_error,
                                   std::abs(spin[i][d] - compact_spin[i][d]));
      }
      if (!compact)
        for (int q = 0; q < d3q19::ndir; ++q)
          route_error =
              std::max(route_error, std::abs(returned[i][q] - reflected[i][q]));
    }
    for (int d = 0; d < 3; ++d)
      LBM_TEST_CHECK(std::isfinite(total.force[d]) &&
                     std::isfinite(total.torque[d]));
    if (compact)
      contact = total;
    else
      odd_error = contact.Error(total);
    reflected.swap(returned);
    spin.swap(compact_spin);
  }

  static bool Affected(case_io::EbDirection const& dir) {
    return dir.routes.size() > 1 ||
           (!dir.routes.empty() && dir.routes.front().reflections != 0);
  }

  // Only odd returns contribute to the baseline impulse. The lever can
  // slide along c_q to the departure point. Its first mass moment needs
  // the EB2 second moment, even for a linear population.
  void AccumulateOdd(DirectionPlan const& job, double mean,
                     Point const& slope) {
    auto const& hit = job.direction->impulse_support;
    auto const& second = job.direction->impulse_second;
    auto const c = Direction(job.q);
    double const intercept = mean - Weight(job.q) - Dot(job.centroid, slope);
    double const mass = hit.volume * intercept + Dot(hit.first_moment, slope);
    Point lever{};
    constexpr int component[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};
    for (int d = 0; d < 3; ++d) {
      lever[d] = job.origin[d] * mass + hit.first_moment[d] * intercept;
      for (int j = 0; j < 3; ++j)
        lever[d] += second[component[d][j]] * slope[j];
    }
    auto const torque = Cross(lever, c);
    for (int d = 0; d < 3; ++d) {
      odd.force[d] -= 2 * mass * c[d];
      odd.torque[d] -= 2 * torque[d];
    }
  }

  double Limit(DirectionPlan const& job, double mean,
               Point const& slope) const {
    double limiter = 1;
    for (auto j = job.first; j < job.end; ++j) {
      auto const& r = routes[j];
      double const delta = Dot(slope, r.centered);
      if (delta < 0)
        limiter = std::min(limiter, r.volume * mean / -delta);
    }
    return limiter < 1 ? std::nextafter(limiter, 0.) : 1.;
  }

  // Exercise the limiter even when physical test states need no clipping.
  // Choose a slope that would give one actual EB2 route negative mass.
  double CheckLimiter() const {
    for (auto const& job : directions) {
      for (auto j = job.first; j < job.end; ++j) {
        auto const& r = routes[j];
        double const norm = Dot(r.centered, r.centered);
        if (norm < 1.e-8)
          continue;
        Point slope = r.centered;
        for (double& v : slope)
          v *= -2 * r.volume / norm;
        double const alpha = Limit(job, 1., slope);
        LBM_TEST_CHECK(alpha > 0 && alpha < 1);
        double residual = 0;
        for (auto k = job.first; k < job.end; ++k) {
          double const delta = alpha * Dot(slope, routes[k].centered);
          LBM_TEST_CHECK(routes[k].volume + delta >= 0);
          residual += delta;
        }
        LBM_TEST_CHECK(std::abs(residual) < 1.e-11);
        return alpha;
      }
    }
    // An unsplit geometry can have no nonzero centered departure moments.
    return 1.;
  }

  void Apply(std::vector<Field> const& post, Positivity* positivity) {
    std::fill(straight.begin(), straight.end(), Field{});
    std::fill(returned.begin(), returned.end(), Field{});
    closure = max_slope = 0;
    limited = 0;
    min_limiter = 1;
    odd = {};
    for (auto const& stencil : stencils) {
      auto const& weights = stencil.coefficients;
      for (auto i = stencil.first; i < stencil.end; ++i) {
        auto const& job = directions[i];
        auto& slope = slopes[job.source][job.q];
        double const mean = post[job.source][job.q];
        for (int d = 0; d < 3; ++d)
          slope[d] = mean * weights.source_coefficient[d];
        for (auto const& n : weights.neighbors) {
          double const f = post[Index(n.cell)][job.q];
          for (int d = 0; d < 3; ++d)
            slope[d] += f * n.coefficient[d];
        }
        double limiter = Limit(job, mean, slope);
        if (positivity)
          limiter = positivity->LimitSlope(job.bound, mean, slope, limiter);
        if (limiter < 1) {
          ++limited;
          min_limiter = std::min(min_limiter, limiter);
        }
        double sum = 0;
        for (auto j = job.first; j < job.end; ++j) {
          auto const& r = routes[j];
          double const delta = limiter * Dot(slope, r.centered);
          double const mass = r.volume * mean + delta;
          LBM_TEST_CHECK(std::isfinite(mass) && mass >= 0);
          sum += delta;
          if (r.reflected)
            returned[r.target][r.q] += mass;
          else
            straight[r.target][r.q] += delta;
        }
        closure = std::max(closure, std::abs(sum));
        for (double& v : slope) {
          v *= limiter;
          max_slope = std::max(max_slope, std::abs(v));
        }
        AccumulateOdd(job, mean, slope);
      }
    }
  }
};
} // namespace lbm3d::tests
#endif
