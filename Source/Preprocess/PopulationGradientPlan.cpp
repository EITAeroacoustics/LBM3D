#include "PopulationGradientPlan.H"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

namespace lbm3d::preprocess {
namespace {

constexpr double gradient_pivot_guard_ulps = 128.;
using Matrix3 = std::array<Point3, 3>;

Point3 SolveCholesky(Matrix3 const& lower, Point3 const& rhs) {
  Point3 forward{};
  for (int row = 0; row < 3; ++row) {
    double value = rhs[row];
    for (int column = 0; column < row; ++column) {
      value -= lower[row][column] * forward[column];
    }
    forward[row] = value / lower[row][row];
  }
  Point3 solution{};
  for (int row = 2; row >= 0; --row) {
    double value = forward[row];
    for (int column = row + 1; column < 3; ++column) {
      value -= lower[column][row] * solution[column];
    }
    solution[row] = value / lower[row][row];
  }
  return solution;
}

Matrix3 FactorNormalMatrix(Matrix3 const& normal) {
  double const trace = normal[0][0] + normal[1][1] + normal[2][2];
  if (!std::isfinite(trace) || trace <= 0.0) {
    throw std::runtime_error("Population gradient stencil has no 3D span.");
  }
  Matrix3 lower{};
  double const pivot_floor =
      gradient_pivot_guard_ulps * std::numeric_limits<double>::epsilon();
  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column <= row; ++column) {
      double value = normal[row][column] / trace;
      for (int prior = 0; prior < column; ++prior) {
        value -= lower[row][prior] * lower[column][prior];
      }
      if (row == column) {
        if (!std::isfinite(value) || value <= pivot_floor) {
          throw std::runtime_error(
              "Population gradient stencil has no 3D span.");
        }
        lower[row][column] = std::sqrt(value);
      } else {
        lower[row][column] = value / lower[column][column];
      }
    }
  }
  return lower;
}

} // namespace

VolumeMoment detail::CheckedMoment(FluidCellMoment const& fluid_moment,
                                   CellIndex const& cell) {
  VolumeMoment const moment = fluid_moment(cell);
  if (!std::isfinite(moment.volume) || moment.volume < 0.0) {
    throw std::invalid_argument(
        "Population gradient has invalid fluid volume.");
  }
  if (moment.volume > 0.0) {
    for (double const coordinate : moment.centroid) {
      if (!std::isfinite(coordinate)) {
        throw std::invalid_argument(
            "Population gradient has invalid fluid centroid.");
      }
    }
  }
  return moment;
}

std::vector<PopulationGradientStencil>
BuildPopulationGradientPlan(std::vector<CellIndex> source_cells,
                            FluidCellMoment const& fluid_moment,
                            ValidGridCell const& valid_cell) {
  return BuildPopulationGradientPlan(std::move(source_cells), fluid_moment,
                                     valid_cell, {});
}

std::vector<PopulationGradientStencil> BuildPopulationGradientPlan(
    std::vector<CellIndex> source_cells, FluidCellMoment const& fluid_moment,
    ValidGridCell const& valid_cell, GradientSlot const& gradient_slot) {
  if (gradient_slot) {
    return detail::BuildIndexedGradientPlan<std::vector<VolumeMoment>>(
        source_cells.data(), source_cells.size(), fluid_moment, valid_cell,
        gradient_slot);
  }
  auto const distinct = detail::PrepareGradientSources(
      source_cells.data(), source_cells.size(), fluid_moment, valid_cell);
  std::map<CellIndex, VolumeMoment> fluid_cache;
  auto const fluid_at = [&](CellIndex const& cell) -> VolumeMoment const& {
    auto [entry, inserted] = fluid_cache.try_emplace(cell);
    if (inserted) {
      entry->second = detail::CheckedMoment(fluid_moment, cell);
    }
    return entry->second;
  };
  return detail::BuildGradientStencils(source_cells.data(), distinct,
                                       valid_cell, std::cref(fluid_at));
}

std::size_t detail::PrepareGradientSources(CellIndex* source_cells,
                                           std::size_t count,
                                           FluidCellMoment const& fluid_moment,
                                           ValidGridCell const& valid_cell) {
  if (!fluid_moment || !valid_cell) {
    throw std::invalid_argument(
        "Population gradient needs fluid moments and grid coverage.");
  }
  if (count == 0)
    return 0;
  if (!source_cells)
    throw std::invalid_argument("Missing population gradient source cells.");
  std::sort(source_cells, source_cells + count);
  auto const end = std::unique(source_cells, source_cells + count);
  return static_cast<std::size_t>(end - source_cells);
}

std::vector<PopulationGradientStencil> detail::BuildGradientStencils(
    CellIndex const* source_cells, std::size_t distinct,
    ValidGridCell const& valid_cell, CachedMoment const& fluid_at) {
  std::vector<PopulationGradientStencil> plan;
  plan.reserve(distinct);
  for (std::size_t pos = 0; pos < distinct; ++pos) {
    CellIndex const& source_cell = source_cells[pos];
    if (!valid_cell(source_cell)) {
      throw std::invalid_argument(
          "Population gradient source leaves the valid grid.");
    }
    // Appending neighbors can reallocate the tile cache.
    VolumeMoment const source = fluid_at(source_cell);
    if (source.volume == 0.0) {
      throw std::invalid_argument(
          "Population gradient source has no fluid volume.");
    }
    struct WeightedNeighbor {
      CellIndex cell;
      double volume;
      Point3 displacement;
    };
    std::array<WeightedNeighbor, 26> neighbors{};
    std::size_t neighbor_count = 0;
    Matrix3 normal{};
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
          if (dx == 0 && dy == 0 && dz == 0) {
            continue;
          }
          CellIndex const cell{source_cell[0] + dx, source_cell[1] + dy,
                               source_cell[2] + dz};
          if (!valid_cell(cell)) {
            continue;
          }
          VolumeMoment const& fluid = fluid_at(cell);
          if (fluid.volume == 0.0) {
            continue;
          }
          Point3 displacement{};
          for (int d = 0; d < 3; ++d) {
            displacement[d] = fluid.centroid[d] - source.centroid[d];
          }
          neighbors[neighbor_count++] = {cell, fluid.volume, displacement};
          for (int row = 0; row < 3; ++row) {
            for (int column = 0; column < 3; ++column) {
              normal[row][column] +=
                  fluid.volume * displacement[row] * displacement[column];
            }
          }
        }
      }
    }
    Matrix3 const lower = FactorNormalMatrix(normal);
    double const trace = normal[0][0] + normal[1][1] + normal[2][2];
    PopulationGradientStencil stencil{source_cell, {}, {}};
    stencil.neighbors.reserve(neighbor_count);
    for (std::size_t index = 0; index < neighbor_count; ++index) {
      WeightedNeighbor const& neighbor = neighbors[index];
      Point3 coefficient = SolveCholesky(lower, neighbor.displacement);
      for (int d = 0; d < 3; ++d) {
        coefficient[d] *= neighbor.volume / trace;
        stencil.source_coefficient[d] -= coefficient[d];
      }
      stencil.neighbors.push_back({neighbor.cell, coefficient});
    }
    plan.push_back(std::move(stencil));
  }
  return plan;
}

} // namespace lbm3d::preprocess
