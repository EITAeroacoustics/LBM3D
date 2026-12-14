#ifndef LBM3D_TESTS_WALL_POSITIVITY_H_
#define LBM3D_TESTS_WALL_POSITIVITY_H_

#include "WallReplay.H"
#include "PopulationReserve.H"
#include <numeric>
#include <set>

namespace lbm3d::tests {

// Geometry-only plan for reflected paths. A row bounds all departures of
// one (source,q). A prefix represents the actual weighted changes before
// a contact. Each side of a split contact must be admissible separately.
struct WallReplay::Positivity {
  struct Box {
    Point lo{}, hi{};
    double Minimum(Point const& slope) const {
      double value = 0;
      for (int d = 0; d < 3; ++d)
        value += slope[d] * (slope[d] < 0 ? hi[d] : lo[d]);
      return value;
    }
  };
  struct Check {
    int row, column;
  };
  struct Hit {
    int first, second;
  };
  struct Chain {
    int row, begin, end;
  };
  std::vector<Box> bounds;
  std::vector<Check> singles;
  std::vector<Chain> chains;
  std::vector<Hit> hits;
  std::vector<int> group;
  std::vector<double> lower, scale;
  struct SpinLink {
    int from, to;
    double norm;
  };
  struct Direct {
    int from, to, q;
    double volume;
  };
  std::vector<SpinLink> spin_links;
  std::vector<Direct> direct;
  std::vector<int> receivers;
  std::vector<double> angular_norm;
  std::array<double, d3q19::ndir> coefficient{};
  bool storage = false;
  std::vector<double> volumes;
  std::vector<double> reserve, spin, impulse, receive, send, extra;
  std::vector<Field> base, loss;
  int spin_risks = 0;
  double min_base = 1, min_scale = 1, min_final = 1;
  int limited_slopes = 0, limited_groups = 0, limited_multi = 0;
  // Reserve a small relative arithmetic margin for the FP64 dot products
  // and at most eight accumulated changes. Never replace a negative f.
  static constexpr double margin =
      1024 * std::numeric_limits<double>::epsilon();

  template <class Plan>
  void Build(WallReplay const& replay, std::vector<Point> const& centers,
             Plan& plan) {
    std::map<std::pair<int, int>, int> rows;
    for (auto& job : plan.directions) {
      job.bound = int(bounds.size());
      rows.emplace(std::make_pair(job.source, job.q), job.bound);
      bounds.emplace_back();
    }
    group.resize(replay.m_columns.size());
    std::iota(group.begin(), group.end(), 0);
    auto root = [&](int i) {
      while (group[i] != i) {
        group[i] = group[group[i]];
        i = group[i];
      }
      return i;
    };
    auto unite = [&](int i, int j) {
      i = root(i);
      j = root(j);
      group[std::max(i, j)] = std::min(i, j);
    };
    for (auto const& [key, facet] : replay.m_facets) {
      for (auto const& [q, column] : facet.columns)
        unite(column, facet.columns.begin()->second);
    }
    std::set<std::pair<int, int>> single_keys;
    std::set<std::vector<int>> chain_keys;
    std::size_t cursor = 0;
    for (auto const& path : replay.m_paths) {
      int const row = rows.at({path.source, path.q});
      auto& box = bounds[row];
      for (int d = 0; d < 3; ++d) {
        double const offset = path.departure[d] - centers[path.source][d];
        box.lo[d] = std::min(box.lo[d], offset);
        box.hi[d] = std::max(box.hi[d], offset);
      }
      if (path.hits == 1) {
        auto const& hit = replay.m_contacts[cursor++];
        single_keys.emplace(row, hit.first);
        if (hit.second >= 0)
          single_keys.emplace(row, hit.second);
        continue;
      }
      std::vector<int> key{row};
      int const first = replay.m_contacts[cursor].first;
      for (int k = 0; k < path.hits; ++k) {
        auto const& hit = replay.m_contacts[cursor++];
        unite(first, hit.first);
        if (hit.second >= 0)
          unite(first, hit.second);
        key.push_back(hit.first);
        key.push_back(hit.second);
      }
      if (chain_keys.insert(key).second) {
        int const begin = int(hits.size());
        for (std::size_t i = 1; i < key.size(); i += 2)
          hits.push_back({key[i], key[i + 1]});
        chains.push_back({row, begin, int(hits.size())});
      }
    }
    LBM_TEST_CHECK(cursor == replay.m_contacts.size());
    std::size_t checked = 0;
    for (auto const& cell : replay.m_geometry)
      for (auto const& packed : cell.guards) {
        int const row = rows.at({Index(cell.source), packed.q});
        ++checked;
        for (int d = 0; d < 3; ++d)
          LBM_TEST_CHECK(std::abs(packed.low[d] - bounds[row].lo[d]) < 1.e-13 &&
                         std::abs(packed.high[d] - bounds[row].hi[d]) < 1.e-13);
        std::vector<int> key{row};
        for (int record : packed.contacts) {
          int const q =
              ((key.size() - 1) / 2) % 2 ? d3q19::opposite[packed.q] : packed.q;
          constexpr int radix = case_io::EbWallGuard::radix;
          for (int code :
               {std::abs(record) % radix, std::abs(record) / radix}) {
            key.push_back(code ? replay.m_facets
                                     .at(case_io::WallFacetCell(
                                         cell.source, replay.m_steps, code))
                                     .columns.at(q)
                               : -1);
          }
          if (record < 0) {
            if (key.size() == 3)
              LBM_TEST_CHECK(single_keys.count({row, key[1]}) == 1);
            else
              LBM_TEST_CHECK(chain_keys.count(key) == 1);
            key.resize(1);
          }
        }
        LBM_TEST_CHECK(key.size() == 1);
      }
    LBM_TEST_CHECK(checked == bounds.size());
    for (auto [row, column] : single_keys)
      singles.push_back({row, column});
    for (int i = 0; i < int(group.size()); ++i)
      group[i] = root(i);
    lower.resize(bounds.size());
    scale.resize(group.size());
    reserve.resize(bounds.size());
    extra.resize(group.size());
    spin.resize(cells);
    impulse.resize(cells);
    receive.resize(cells);
    send.resize(cells);
    base.resize(cells);
    if (storage)
      volumes.resize(cells);
    loss.resize(cells);
    std::vector<bool> active(cells);
    for (auto const& row : plan.deposits) {
      active[row.target] = true;
      angular_norm.push_back(std::sqrt(Dot(row.angular, row.angular)));
    }
    for (int q = 1; q < d3q19::ndir; ++q) {
      auto const c = Direction(q);
      coefficient[q] = 3 * Weight(q) * std::sqrt(Dot(c, c));
    }
    auto touched = active;
    for (auto const& cell : replay.m_geometry) {
      int const source = Index(cell.source);
      if (!active[source])
        continue;
      WithSpinStencil(
          cell, centers,
          [&](auto const& stencil, auto const& radius, auto const& solve) {
            auto const inverse = solve.invert();
            double norm = 0;
            for (int i = 0; i < 3; ++i)
              for (int j = 0; j < 3; ++j)
                norm += inverse(i, j) * inverse(i, j);
            LBM_TEST_CHECK(std::isfinite(norm));
            for (auto [neighbor, volume] : stencil) {
              touched[neighbor] = true;
              auto const arm = radius(neighbor);
              spin_links.push_back(
                  {source, neighbor, volume * std::sqrt(norm * Dot(arm, arm))});
            }
          });
    }
    for (auto const& cell : replay.m_geometry) {
      if (cell.fluid.volume <= 0)
        continue;
      int const source = Index(cell.source);
      if (storage)
        volumes[source] = cell.fluid.volume;
      if (touched[source])
        receivers.push_back(source);
      for (int q = 1; q < d3q19::ndir; ++q)
        for (auto const& r : cell.directions[q].routes)
          if (!r.reflections && touched[Index(r.target)])
            direct.push_back({source, Index(r.target), q, r.departure.volume});
    }
  }

  std::size_t StaticBytes() const {
    return bounds.size() * sizeof(Box) + singles.size() * sizeof(Check) +
           chains.size() * sizeof(Chain) + hits.size() * sizeof(Hit) +
           (group.size() + receivers.size()) * sizeof(int) +
           spin_links.size() * sizeof(SpinLink) +
           direct.size() * sizeof(Direct) +
           angular_norm.size() * sizeof(double) + sizeof(coefficient);
  }

  void Reset() {
    min_base = min_final = min_scale = 1;
    spin_risks = 0;
    limited_slopes = limited_groups = limited_multi = 0;
    std::fill(scale.begin(), scale.end(), 1.);
  }
  double LimitSlope(int row, double mean, Point const& slope, double limiter) {
    LBM_TEST_CHECK(std::isfinite(mean) && mean > 0);
    double const delta = bounds[row].Minimum(slope);
    LBM_TEST_CHECK(std::isfinite(delta));
    reserve[row] = margin * mean;
    if (mean + limiter * delta < 2 * reserve[row]) {
      limiter = (1 - 2 * margin) * mean / (-delta);
      ++limited_slopes;
    }
    Point limited = slope;
    for (double& v : limited)
      v *= limiter;
    lower[row] = mean + bounds[row].Minimum(limited);
    LBM_TEST_CHECK(lower[row] > reserve[row]);
    min_base = std::min(min_base, lower[row]);
    return limiter;
  }

  double Factor(int column) const { return scale[group[column]]; }
  void LimitChanges(std::vector<double>& change) {
    auto constrain = [&](int row, int column, double delta, double magnitude,
                         bool multi) {
      LBM_TEST_CHECK(std::isfinite(delta));
      double& alpha = scale[group[column]];
      double const cost = margin * magnitude - delta;
      if (cost > 0 && lower[row] - alpha * cost < reserve[row]) {
        alpha = (lower[row] - reserve[row]) / cost;
        if (multi)
          ++limited_multi;
      }
    };
    for (auto const& c : singles)
      constrain(c.row, c.column, change[c.column], std::abs(change[c.column]),
                false);
    for (auto const& chain : chains) {
      double prefix = 0, magnitude = 0;
      for (int j = chain.begin; j < chain.end; ++j) {
        auto const& h = hits[j];
        constrain(chain.row, h.first, prefix + change[h.first],
                  magnitude + std::abs(change[h.first]), true);
        if (h.second >= 0)
          constrain(chain.row, h.second, prefix + change[h.second],
                    magnitude + std::abs(change[h.second]), true);
        magnitude += h.second < 0 ? std::abs(change[h.first])
                                  : 0.5 * (std::abs(change[h.first]) +
                                           std::abs(change[h.second]));
        prefix += h.second < 0 ? change[h.first]
                               : 0.5 * (change[h.first] + change[h.second]);
      }
    }
  }

  // The spin couple reaches neighboring slots. Bound the absolute transfer
  // by ||I^-1||_F |arm| volume times the sum of absolute torque increments.
  // No cancellation is assumed between groups, even after local rescaling.
  template <class ReconstructionData>
  void LimitWriteback(ReconstructionData const& plan,
                      std::vector<Field> const& post,
                      std::vector<double>& change) {
    for (int i : receivers)
      base[i] = plan.returned[i];
    for (auto const& r : direct)
      base[r.to][r.q] += r.volume * post[r.from][r.q];
    for (int i : receivers) {
      for (int q = 1; q < d3q19::ndir; ++q)
        base[i][q] += plan.straight[i][q];
      loss[i] = {};
      spin[i] = impulse[i] = 0;
      receive[i] = 1;
    }
    std::size_t index = 0;
    for (auto const& r : plan.deposits) {
      double const delta = change[r.column] * Factor(r.column);
      loss[r.target][r.q] += r.volume * std::max(0., -delta);
      spin[r.target] += std::abs(delta) * angular_norm[index++];
    }
    for (auto const& link : spin_links)
      impulse[link.to] += link.norm * spin[link.from];
    for (int i : receivers)
      for (int q = 1; q < d3q19::ndir; ++q) {
        double const cost = loss[i][q] + coefficient[q] * impulse[i];
        double const mass = base[i][q];
        LBM_TEST_CHECK(mass > 0 && std::isfinite(mass) && std::isfinite(cost));
        double const available =
            storage ? AvailableMass(mass, volumes[i], Weight(q))
                    : (1 - margin) * mass;
        LBM_TEST_CHECK(available > 0);
        if (cost > available) {
          receive[i] = std::min(receive[i], available / cost);
          ++spin_risks;
        }
      }
    if (spin_risks) {
      for (int i : receivers)
        send[i] = receive[i];
      for (auto const& link : spin_links)
        send[link.from] = std::min(send[link.from], receive[link.to]);
      std::fill(extra.begin(), extra.end(), 1.);
      for (auto const& r : plan.deposits) {
        auto& beta = extra[group[r.column]];
        beta = std::min(beta, send[r.target]);
      }
      for (std::size_t i = 0; i < scale.size(); ++i) {
        min_final = std::min(min_final, extra[i]);
        scale[i] *= extra[i];
      }
    }
    for (std::size_t i = 0; i < change.size(); ++i) {
      if (scale[i] < 1)
        ++limited_groups;
      min_scale = std::min(min_scale, scale[i]);
      change[i] *= Factor(int(i));
    }
  }
};
} // namespace lbm3d::tests
#endif
