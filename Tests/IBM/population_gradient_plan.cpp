#include "PopulationGradientPlan.H"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using lbm3d::preprocess::BuildPopulationGradientPlan;
using lbm3d::preprocess::CellIndex;
using lbm3d::preprocess::Point3;
using lbm3d::preprocess::PopulationGradientStencil;
using lbm3d::preprocess::VolumeMoment;

namespace {

Point3 Apply(PopulationGradientStencil const& stencil,
             lbm3d::preprocess::FluidCellMoment const& fluid,
             Point3 const& affine_gradient, double constant) {
  auto value = [&](CellIndex const& cell) {
    Point3 const centroid = fluid(cell).centroid;
    return constant + affine_gradient[0] * centroid[0] +
           affine_gradient[1] * centroid[1] + affine_gradient[2] * centroid[2];
  };
  Point3 gradient{};
  double const source_value = value(stencil.source_cell);
  for (int d = 0; d < 3; ++d) {
    gradient[d] = stencil.source_coefficient[d] * source_value;
  }
  for (auto const& neighbor : stencil.neighbors) {
    double const neighbor_value = value(neighbor.cell);
    for (int d = 0; d < 3; ++d) {
      gradient[d] += neighbor.coefficient[d] * neighbor_value;
    }
  }
  return gradient;
}

void CheckAffine(PopulationGradientStencil const& stencil,
                 lbm3d::preprocess::FluidCellMoment const& fluid) {
  assert(stencil.neighbors.size() <= 26);
  for (std::size_t index = 1; index < stencil.neighbors.size(); ++index) {
    assert(stencil.neighbors[index - 1].cell < stencil.neighbors[index].cell);
  }
  for (int q = 0; q < 19; ++q) {
    Point3 const expected{0.1 + q * 0.03, -0.2 + q * 0.01, 0.4 - q * 0.02};
    Point3 const actual = Apply(stencil, fluid, expected, 0.8 + q * 0.05);
    for (int d = 0; d < 3; ++d) {
      assert(std::abs(actual[d] - expected[d]) < 2.0e-12);
    }
  }
}

void CheckSamePlan(std::vector<PopulationGradientStencil> const& reference,
                   std::vector<PopulationGradientStencil> const& actual) {
  assert(reference.size() == actual.size());
  for (std::size_t source = 0; source < reference.size(); ++source) {
    auto const& a = reference[source];
    auto const& b = actual[source];
    assert(a.source_cell == b.source_cell);
    assert(a.source_coefficient == b.source_coefficient);
    assert(a.neighbors.size() == b.neighbors.size());
    for (std::size_t n = 0; n < a.neighbors.size(); ++n) {
      assert(a.neighbors[n].cell == b.neighbors[n].cell);
      assert(a.neighbors[n].coefficient == b.neighbors[n].coefficient);
    }
  }
}

void CheckPlanarCut() {
  auto fluid = [](CellIndex const& cell) -> VolumeMoment {
    if (cell[0] < 0) {
      return {};
    }
    return {cell[0] == 0 ? 0.8 : 1.0,
            {cell[0] == 0 ? 0.6 : cell[0] + 0.5, cell[1] + 0.5, cell[2] + 0.5}};
  };
  auto valid = [](CellIndex const& cell) {
    return cell[0] >= -2 && cell[0] <= 3 && cell[1] >= -2 && cell[1] <= 2 &&
           cell[2] >= -2 && cell[2] <= 2;
  };
  std::map<CellIndex, int> queries;
  auto const plan = BuildPopulationGradientPlan(
      {{1, 0, 0}, {0, 0, 0}, {1, 0, 0}},
      [&](CellIndex const& cell) {
        ++queries[cell];
        return fluid(cell);
      },
      valid);
  for (auto const& [cell, count] : queries) {
    (void)cell;
    assert(count == 1);
  }
  auto const reordered =
      BuildPopulationGradientPlan({{0, 0, 0}, {1, 0, 0}}, fluid, valid);
  assert(plan.size() == 2);
  CheckSamePlan(plan, reordered);
  // Two adjacent sources visit 36 cells, including the solid plane x = -1.
  std::array<int, 4 * 3 * 3> slots;
  slots.fill(-1);
  std::map<CellIndex, int> indexed_queries;
  auto const indexed = BuildPopulationGradientPlan(
      {{1, 0, 0}, {0, 0, 0}, {1, 0, 0}},
      [&](CellIndex const& cell) {
        ++indexed_queries[cell];
        return fluid(cell);
      },
      valid,
      [&](CellIndex const& cell) -> int& {
        return slots.at(cell[0] + 1 + 4 * (cell[1] + 1 + 3 * (cell[2] + 1)));
      });
  assert(queries.size() == slots.size() && indexed_queries == queries);
  CheckSamePlan(plan, indexed);
  for (auto const& stencil : plan)
    CheckAffine(stencil, fluid);
  assert(plan.front().neighbors.size() == 17);
}

void CheckThreeDimensionalCut() {
  // Prescribed asymmetric volume and centroid data, independent of any mesh.
  auto fluid = [](CellIndex const& cell) -> VolumeMoment {
    double const shift = 0.04 * (cell[0] + cell[1] + cell[2]);
    return {0.5 + shift,
            {cell[0] + 0.45, cell[1] + 0.5 + shift, cell[2] + 0.6}};
  };
  auto valid = [](CellIndex const& cell) {
    return cell[0] >= -2 && cell[0] <= 2 && cell[1] >= -2 && cell[1] <= 2 &&
           cell[2] >= -2 && cell[2] <= 2;
  };
  std::vector<CellIndex> const sources{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  auto const plan = BuildPopulationGradientPlan(sources, fluid, valid);
  assert(plan.size() == sources.size());
  for (auto const& stencil : plan) {
    VolumeMoment const cut = fluid(stencil.source_cell);
    assert(cut.volume > 0.0 && cut.volume < 1.0);
    bool shifted_centroid = false;
    for (int d = 0; d < 3; ++d) {
      shifted_centroid |=
          std::abs(cut.centroid[d] - stencil.source_cell[d] - 0.5) > 1.0e-3;
    }
    assert(shifted_centroid);
    CheckAffine(stencil, fluid);
  }
}

void CheckSingularStencil() {
  auto fluid = [](CellIndex const& cell) -> VolumeMoment {
    return {1.0, {cell[0] + 0.5, cell[1] + 0.5, cell[2] + 0.5}};
  };
  auto line = [](CellIndex const& cell) {
    return cell[0] >= -1 && cell[0] <= 1 && cell[1] == 0 && cell[2] == 0;
  };
  for (bool indexed : {false, true}) {
    std::array<int, 3> slots{-1, -1, -1};
    bool rejected = false;
    try {
      if (indexed) {
        BuildPopulationGradientPlan({{0, 0, 0}}, fluid, line,
                                    [&](CellIndex const& cell) -> int& {
                                      assert(line(cell));
                                      return slots.at(cell[0] + 1);
                                    });
      } else {
        BuildPopulationGradientPlan({{0, 0, 0}}, fluid, line);
      }
    } catch (std::runtime_error const& error) {
      rejected = std::string(error.what()) ==
                 "Population gradient stencil has no 3D span.";
    }
    assert(rejected);
  }
  for (int invalid_slot : {-2, 0}) {
    bool rejected = false;
    try {
      BuildPopulationGradientPlan(
          {{0, 0, 0}}, fluid, line,
          [&](CellIndex const&) -> int& { return invalid_slot; });
    } catch (std::invalid_argument const& error) {
      rejected = std::string(error.what()) ==
                 "Invalid population gradient cache slot.";
    }
    assert(rejected);
  }
}

} // namespace

int main() {
  CheckPlanarCut();
  CheckThreeDimensionalCut();
  CheckSingularStencil();
}
