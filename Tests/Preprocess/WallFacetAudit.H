#ifndef LBM3D_TESTS_WALL_FACET_AUDIT_H_
#define LBM3D_TESTS_WALL_FACET_AUDIT_H_

#include "TestCheck.H"
#include "WallBalance.H"
#include <D3Q19.H>
#include <Equilibrium.H>
#include <EbTransportData.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_MultiCutFab.H>
#include <AMReX_MultiFab.H>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>

namespace lbm3d::tests {

// Serial, tiny manufactured fixture. A face is an EB2 fine-cell facet.
// Compare assigning the trace to the closest incident facet vs splitting
// equally. Neither policy is installed in the production transport.
class WallFacetAudit {
  using Point = std::array<double, 3>;
  using Cell = std::array<int, 3>;
  struct Support {
    double volume = 0;
    Point first{};
    void Add(Point const& point, double weight) {
      volume += weight;
      for (int d = 0; d < 3; ++d)
        first[d] += weight * point[d];
    }
  };
  struct Facet {
    Point center{}, normal{};
    double area = 0;
    std::array<std::array<Support, d3q19::ndir>, 2> support{};
  };
  std::map<Cell, Facet> m_facets;
  struct Target {
    double volume = 0;
    std::array<double, d3q19::ndir> arrival{};
    std::map<std::pair<int, Cell>, double> event_volume;
  };
  std::map<Cell, Target> m_targets;
  static bool Interior(Cell const& cell) {
    return std::all_of(cell.begin(), cell.end(),
                       [](int i) { return i >= 4 && i < 8; });
  }
  static Cell Index(amrex::IntVect const& cell) {
    return {cell[0], cell[1], cell[2]};
  }
  static double Distance(Facet const& facet, Point const& point) {
    double distance = 0;
    for (int d = 0; d < 3; ++d) {
      double const delta = facet.center[d] - point[d];
      distance += delta * delta;
    }
    return distance;
  }

  using Patches = std::map<Cell, std::vector<WallColumn>>;

  // Keep disjoint, bounded groups. Only a failed patch may borrow one
  // face neighbor. Compare all moments about the failed patch center.
  static BalanceResult PairFailures(Patches const& patches) {
    std::set<Cell> used;
    BalanceResult result;
    for (auto const& [origin, columns] : patches) {
      if (used.contains(origin))
        continue;
      BalanceResult original;
      original.Check(columns);
      if (!original.negative && !original.incompatible)
        continue;
      double best = std::numeric_limits<double>::infinity();
      Cell neighbor{};
      std::vector<WallColumn> selected;
      for (int axis = 0; axis < 3; ++axis)
        for (int sign : {-1, 1}) {
          Cell candidate = origin;
          candidate[axis] += sign;
          if (used.contains(candidate) || !patches.contains(candidate))
            continue;
          auto trial = columns;
          for (auto entry : patches.at(candidate)) {
            auto& moment = entry.moment;
            int const next = (axis + 1) % 3, last = (axis + 2) % 3;
            moment[3 + last] += 2 * sign * moment[next];
            moment[3 + next] -= 2 * sign * moment[last];
            trial.push_back(entry);
          }
          BalanceResult check;
          check.Check(trial);
          if (!check.negative && !check.incompatible &&
              check.max_mass_residual < 1.e-10 && check.max_residual < 1.e-10 &&
              check.max_change < best) {
            best = check.max_change;
            selected = std::move(trial);
            neighbor = candidate;
          }
        }
      if (!selected.empty()) {
        used.insert(origin);
        used.insert(neighbor);
        result.Check(selected);
      }
    }
    for (auto const& [cell, columns] : patches)
      if (!used.contains(cell))
        result.Check(columns);
    return result;
  }

public:
  void Build(amrex::EBFArrayBoxFactory const& factory) {
    LBM_TEST_CHECK(amrex::ParallelDescriptor::NProcs() == 1);
    for (amrex::MFIter tile(factory.getVolFrac()); tile.isValid(); ++tile) {
      auto const flags = factory.getMultiEBCellFlagFab().const_array(tile);
      for (amrex::BoxIterator it(tile.validbox()); it.ok(); ++it) {
        auto const& cell = it();
        if (!flags(cell).isSingleValued())
          continue;
        auto& facet = m_facets[Index(cell)];
        facet.area = factory.getBndryArea()[tile](cell, 0);
        for (int d = 0; d < 3; ++d) {
          facet.center[d] =
              cell[d] + 0.5 + factory.getBndryCent()[tile](cell, d);
          facet.normal[d] = factory.getBndryNormal()[tile](cell, d);
        }
      }
    }
  }

  void Add(amrex::IntVect const& here, amrex::IntVect const& there,
           Point const& point, int q, double weight) {
    auto first = m_facets.find(Index(here));
    auto second = m_facets.find(Index(there));
    if (first == m_facets.end())
      std::swap(first, second);
    LBM_TEST_CHECK(first != m_facets.end());
    if (second == m_facets.end()) {
      for (auto& policy : first->second.support)
        policy[q].Add(point, weight);
      return;
    }
    double const left = Distance(first->second, point);
    double const right = Distance(second->second, point);
    if (right < left || (right == left && second->first < first->first))
      std::swap(first, second);
    first->second.support[0][q].Add(point, weight);
    first->second.support[1][q].Add(point, 0.5 * weight);
    second->second.support[1][q].Add(point, 0.5 * weight);
  }

  // Independent uniform co-motion test on the inner 4^3 transport cells.
  void RecordEvent(amrex::IntVect const& here, amrex::IntVect const& there,
                   amrex::IntVect const& target, int out, double volume) {
    if (!Interior(Index(target)))
      return;
    auto& events = m_targets[Index(target)].event_volume;
    bool const left = m_facets.contains(Index(here)),
               right = m_facets.contains(Index(there));
    LBM_TEST_CHECK(left || right);
    double const share = left && right ? volume / 2 : volume;
    if (left)
      events[{out, Index(here)}] += share;
    if (right)
      events[{out, Index(there)}] += share;
  }
  void RecordTarget(case_io::EbTransportCell const& cell) {
    if (Interior(cell.source))
      m_targets[cell.source].volume = cell.fluid.volume;
    for (int q = 0; q < d3q19::ndir; ++q)
      for (auto const& route : cell.directions[q].routes) {
        if (!Interior(route.target))
          continue;
        int const out = route.reflections % 2 ? d3q19::opposite[q] : q;
        m_targets[route.target].arrival[out] += route.departure.volume;
      }
  }
  void CheckTargets(Point const& velocity) const {
    // q and opposite have the same weight. Raw increments telescope to
    // f_eq(out); centering subtracts one weighted mean at every hit.
    std::array<double, d3q19::ndir> equilibrium{};
    for (int q = 0; q < d3q19::ndir; ++q)
      equilibrium[q] = Equilibrium(1., d3q19::cx[q], d3q19::cy[q], d3q19::cz[q],
                                   1., velocity[0], velocity[1], velocity[2]);
    double raw = 0, centered = 0;
    int active = 0;
    for (auto const& [cell, target] : m_targets) {
      if (!target.volume) {
        for (double value : target.arrival)
          LBM_TEST_CHECK(value == 0.);
        continue;
      }
      ++active;
      std::array<double, d3q19::ndir> removal{};
      for (auto const& [key, volume] : target.event_volume) {
        auto const& support = m_facets.at(key.second).support[1];
        double sum = 0, total = 0;
        for (int q = 0; q < d3q19::ndir; ++q) {
          double const weight = d3q19::weight_numerators[q] * support[q].volume;
          total += weight;
          sum += weight * (equilibrium[d3q19::opposite[q]] - equilibrium[q]);
        }
        LBM_TEST_CHECK(total > 0.);
        removal[key.first] += volume * sum / total;
      }
      for (int q = 0; q < d3q19::ndir; ++q) {
        double const error =
            (target.arrival[q] - target.volume) * equilibrium[q];
        raw = std::max(raw, std::abs(error) / target.volume);
        centered =
            std::max(centered, std::abs(error - removal[q]) / target.volume);
      }
    }
    LBM_TEST_CHECK(active > 0 && raw < 1.e-11);
    std::cout << std::setprecision(17) << "target_error " << active << " "
              << raw << " " << centered << '\n';
  }

  // Stream only the small serial fixture to the independent moment audit.
  void WriteSupports(int steps, bool interior_only, bool shear) const {
    std::cout << std::setprecision(17);
    for (int q = 0; q < d3q19::ndir; ++q)
      std::cout << "velocity " << d3q19::cx[q] << " " << d3q19::cy[q] << " "
                << d3q19::cz[q] << " " << d3q19::weight_numerators[q] << '\n';
    for (auto const& [cell, facet] : m_facets) {
      // Exclude incomplete plane stencils near the box boundary.
      if (interior_only &&
          std::any_of(cell.begin(), cell.end(), [steps](int i) {
            return i < 2 * steps || i >= 10 * steps;
          }))
        continue;
      std::cout << "support";
      for (int i : cell)
        std::cout << " " << i;
      for (double value : facet.normal)
        std::cout << " " << value;
      for (auto const& policy : facet.support)
        for (auto const& entry : policy)
          std::cout << " " << entry.volume;
      std::cout << '\n';
      if (shear) {
        // Area and volume-weighted contact arms in transport-cell units.
        std::cout << "shear " << facet.area / (steps * steps);
        for (auto const& policy : facet.support)
          for (auto const& entry : policy)
            for (int d = 0; d < 3; ++d)
              std::cout << " "
                        << (entry.first[d] - entry.volume * facet.center[d]) /
                               steps;
        std::cout << '\n';
      }
    }
  }

  void Report(amrex::RealArray const& center, int steps, bool exact_arm,
              double omega) const {
    for (int policy = 0; policy < 2; ++policy) {
      long active = 0, unbalanced = 0;
      double worst = 0, absolute = 0, total = 0;
      Cell witness{};
      BalanceResult single;
      Patches patches;
      for (auto const& [cell, facet] : m_facets) {
        // Local constant co-moving test at unit density.
        Point velocity{0., -omega * (facet.center[2] / steps - center[2]),
                       omega * (facet.center[1] / steps - center[1])};
        double normal_speed = 0;
        for (int d = 0; d < 3; ++d)
          normal_speed += velocity[d] * facet.normal[d];
        double speed2 = 0;
        for (int d = 0; d < 3; ++d) {
          velocity[d] -= normal_speed * facet.normal[d];
          speed2 += velocity[d] * velocity[d];
        }
        double balance = 0, scale = 0;
        std::vector<WallColumn> columns;
        Cell patch{};
        Point arm{};
        for (int d = 0; d < 3; ++d) {
          patch[d] = cell[d] / (2 * steps);
          arm[d] = facet.center[d] / steps - (patch[d] * 2 + 1);
        }
        for (int q = 1; q < d3q19::ndir; ++q) {
          double const projection = d3q19::cx[q] * velocity[0] +
                                    d3q19::cy[q] * velocity[1] +
                                    d3q19::cz[q] * velocity[2];
          double const weighted = facet.support[policy][q].volume *
                                  d3q19::weight_numerators[q] / 36.;
          scale += weighted;
          if (weighted > 0) {
            // Exact third-order equilibrium difference f_eq(-q)-f_eq(q).
            double const change =
                -weighted * projection *
                (6 + 9 * projection * projection - 9 * speed2);
            balance += change;
            if (exact_arm) {
              auto const& support = facet.support[policy][q];
              for (int d = 0; d < 3; ++d)
                arm[d] = support.first[d] / support.volume / steps -
                         (patch[d] * 2 + 1);
            }
            double const desired =
                weighted * (1 + 4.5 * projection * projection - 1.5 * speed2) +
                0.5 * change;
            double const x = d3q19::cx[q], y = d3q19::cy[q], z = d3q19::cz[q];
            columns.push_back(
                {{x, y, z, arm[1] * z - arm[2] * y, arm[2] * x - arm[0] * z,
                  arm[0] * y - arm[1] * x},
                 weighted,
                 desired,
                 change,
                 columns.empty()});
          }
        }
        if (scale == 0)
          continue;
        single.Check(columns);
        auto& combined = patches[patch];
        combined.insert(combined.end(), columns.begin(), columns.end());
        ++active;
        total += scale;
        absolute += std::abs(balance);
        if (std::abs(balance) > 1.e-12 * scale)
          ++unbalanced;
        if (std::abs(balance) > worst) {
          worst = std::abs(balance);
          witness = cell;
        }
      }
      LBM_TEST_CHECK(total > 0);
      BalanceResult joint;
      for (auto const& item : patches)
        joint.Check(item.second);
      auto const paired = PairFailures(patches);
      for (auto const& result : {single, joint, paired}) {
        LBM_TEST_CHECK(std::isfinite(result.max_change) &&
                       result.max_residual < 1.e-10 &&
                       result.max_mass_residual < 1.e-10);
      }
      std::cout << "facet policy=" << (policy == 0 ? "nearest" : "split")
                << " arm=" << (exact_arm ? "contact" : "centroid")
                << " omega=" << omega << " n=" << steps
                << " shift=" << center[0] - 6.1
                << " single_bad=" << single.incompatible
                << " single_neg=" << single.negative
                << " single_max=" << single.max_change
                << " single_res=" << single.max_residual
                << " paired=" << paired.groups
                << " paired_bad=" << paired.incompatible
                << " paired_neg=" << paired.negative
                << " paired_max=" << paired.max_change
                << " paired_res=" << paired.max_residual
                << " paired_mass=" << paired.max_mass_residual
                << " joint=" << joint.groups
                << " joint_bad=" << joint.incompatible
                << " joint_neg=" << joint.negative
                << " joint_max=" << joint.max_change
                << " joint_res=" << joint.max_residual << " active=" << active
                << " unbalanced=" << unbalanced << " l1=" << absolute / total
                << " max=" << worst << " witness=" << witness[0] << ","
                << witness[1] << "," << witness[2] << '\n';
    }
  }
};
} // namespace lbm3d::tests
#endif
