#ifndef LBM3D_TESTS_WALL_BALANCE_H_
#define LBM3D_TESTS_WALL_BALANCE_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace lbm3d::tests {

// A column describes the change in absolute wall impulse and angular
// impulse per unit added reflected mass, with a specified lever arm.
struct WallColumn {
  std::array<double, 6> moment;
  double weight;
  double desired;
  double change;
  bool first_on_facet;
};

struct BalanceResult {
  long groups = 0;
  long incompatible = 0;
  long negative = 0;
  double max_residual = 0;
  double max_change = 0;
  double max_mass_residual = 0;

  void Check(std::vector<WallColumn> const& entries,
             std::vector<double>* corrections = nullptr,
             std::vector<double> const* fixed = nullptr) {
    if (corrections)
      corrections->assign(entries.size(), 0.0);
    ++groups;
    // Minimize sum(delta^2 / weight) in coordinates delta / sqrt(weight).
    // Eliminate each facet mass row first. The remaining six rows preserve
    // the patch impulse and torque of the original moving-wall correction.
    using Row = std::vector<double>;
    auto dot = [](Row const& left, Row const& right) {
      double result = 0;
      for (std::size_t i = 0; i < left.size(); ++i)
        result += left[i] * right[i];
      return result;
    };
    auto locked = [&](std::size_t i) {
      return fixed && std::isfinite((*fixed)[i]);
    };
    Row mass;
    std::vector<std::size_t> starts;
    for (auto const& entry : entries) {
      if (entry.first_on_facet)
        starts.push_back(mass.size());
      mass.push_back(locked(mass.size()) ? 0. : std::sqrt(entry.weight));
    }
    starts.push_back(entries.size());
    // Tiny cut supports make the six centered rows nearly dependent.
    // Reproject against the disjoint mass rows on both passes as well.
    std::vector<Row> basis;
    auto project = [&](Row& row) {
      for (int pass = 0; pass < 2; ++pass) {
        for (std::size_t group = 1; group < starts.size(); ++group) {
          double product = 0, volume = 0;
          for (auto i = starts[group - 1]; i < starts[group]; ++i) {
            product += row[i] * mass[i];
            volume += mass[i] * mass[i];
          }
          if (volume == 0.)
            continue;
          for (auto i = starts[group - 1]; i < starts[group]; ++i)
            row[i] -= mass[i] * (product / volume);
        }
        for (auto const& unit : basis) {
          double const coefficient = dot(row, unit);
          for (std::size_t i = 0; i < row.size(); ++i)
            row[i] -= coefficient * unit[i];
        }
      }
    };
    double const scale = dot(mass, mass);
    Row solution(entries.size(), 0.);
    std::array<Row, 6> moments;
    for (auto& row : moments)
      row.resize(entries.size());
    for (std::size_t group = 1; group < starts.size(); ++group) {
      auto const begin = starts[group - 1], end = starts[group];
      double balance = 0, volume = 0;
      std::array<double, 6> means{};
      for (auto i = begin; i < end; ++i) {
        balance += entries[i].change;
        if (locked(i)) {
          balance += (*fixed)[i];
          continue;
        }
        volume += entries[i].weight;
        for (int m = 0; m < 6; ++m)
          means[m] += entries[i].weight * entries[i].moment[m];
      }
      if (volume == 0.) {
        ++incompatible;
        return;
      }
      for (auto i = begin; i < end; ++i) {
        solution[i] = -balance * mass[i] / volume;
        for (int m = 0; m < 6; ++m)
          moments[m][i] = mass[i] * (entries[i].moment[m] - means[m] / volume);
      }
    }
    for (int m = 0; m < 6; ++m) {
      auto& row = moments[m];
      double rhs = 0;
      for (std::size_t i = 0; i < entries.size(); ++i)
        rhs -= locked(i) ? entries[i].moment[m] * (*fixed)[i]
                         : mass[i] * entries[i].moment[m] * solution[i];
      project(row);
      double const norm = std::sqrt(dot(row, row));
      if (norm <= 1.e-12 * std::sqrt(scale)) {
        if (std::abs(rhs) > 1.e-12 * scale) {
          ++incompatible;
          return;
        }
        continue;
      }
      for (std::size_t i = 0; i < entries.size(); ++i) {
        row[i] /= norm;
        solution[i] += row[i] * (rhs / norm);
      }
      basis.push_back(row);
    }
    std::array<double, 6> residual{};
    bool invalid = false;
    for (std::size_t group = 1; group < starts.size(); ++group) {
      double balance = 0, volume = 0;
      for (auto i = starts[group - 1]; i < starts[group]; ++i) {
        auto const& entry = entries[i];
        double const delta = locked(i) ? (*fixed)[i] : mass[i] * solution[i];
        if (corrections)
          (*corrections)[i] = delta;
        if (!std::isfinite(delta) || entry.desired + delta < 0)
          invalid = true;
        max_change = std::max(max_change, std::abs(delta) / entry.weight);
        balance += entry.change + delta;
        volume += entry.weight;
        for (int m = 0; m < 6; ++m)
          residual[m] += entry.moment[m] * delta;
      }
      max_mass_residual =
          std::max(max_mass_residual, std::abs(balance) / volume);
    }
    for (double value : residual)
      max_residual = std::max(max_residual, std::abs(value) / scale);
    if (invalid)
      ++negative;
  }
};
} // namespace lbm3d::tests
#endif
