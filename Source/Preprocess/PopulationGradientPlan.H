#ifndef LBM3D_PREPROCESS_POPULATION_GRADIENT_PLAN_H_
#define LBM3D_PREPROCESS_POPULATION_GRADIENT_PLAN_H_

#include "SurfelTypes.H"
#include <ReflectedTransportData.H>

#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>
#include <vector>

namespace lbm3d::preprocess {

using CellIndex = std::array<int, 3>;
struct VolumeMoment {
  double volume = 0.;
  Point3 centroid{};
};
using FluidCellMoment = std::function<VolumeMoment(CellIndex const&)>;
using ValidGridCell = std::function<bool(CellIndex const&)>;

using PopulationGradientNeighbor = case_io::GradientNeighborData;
using PopulationGradientStencil = case_io::GradientStencilData;

// Build one geometric stencil per distinct fluid source cell. For each
// postcollision population f*_q, its gradient is source_coefficient*f*_q(x)
// plus the sum of neighbor.coefficient*f*_q(neighbor.cell). The 26 adjacent
// cells are considered in fixed index order; invalid or solid cells are
// omitted. The coefficients use fluid volumes and fluid centroids, not voxel
// centers. The same stencil is reused for every q.
std::vector<PopulationGradientStencil>
BuildPopulationGradientPlan(std::vector<CellIndex> source_cells,
                            FluidCellMoment const& fluid_moment,
                            ValidGridCell const& valid_cell);

// A tile can supply one distinct, stable slot per valid cell. Initialize
// slots to -1 and give this call exclusive use. Discard the slots together
// with the tile, including on failure. An empty callback uses the map cache.
using GradientSlot = std::function<int&(CellIndex const&)>;
std::vector<PopulationGradientStencil> BuildPopulationGradientPlan(
    std::vector<CellIndex> source_cells, FluidCellMoment const& fluid_moment,
    ValidGridCell const& valid_cell, GradientSlot const& gradient_slot);

namespace detail {
std::size_t PrepareGradientSources(CellIndex* source_cells, std::size_t count,
                                   FluidCellMoment const& fluid_moment,
                                   ValidGridCell const& valid_cell);
VolumeMoment CheckedMoment(FluidCellMoment const& fluid_moment,
                           CellIndex const& cell);

// Each reference is valid only until the next lookup.
using CachedMoment = std::function<VolumeMoment const&(CellIndex const&)>;
std::vector<PopulationGradientStencil>
BuildGradientStencils(CellIndex const* source_cells, std::size_t distinct,
                      ValidGridCell const& valid_cell,
                      CachedMoment const& fluid_at);

// Borrow an exclusive contiguous range for this call. Sorting and duplicate
// removal overwrite its contents. A null pointer is valid only at size zero.
// Store moments only for visited cells. The slots outlive cache reallocations.
template <class Storage>
std::vector<PopulationGradientStencil>
BuildIndexedGradientPlan(CellIndex* source_cells, std::size_t count,
                         FluidCellMoment const& fluid_moment,
                         ValidGridCell const& valid_cell,
                         GradientSlot const& gradient_slot) {
  if (!gradient_slot)
    throw std::invalid_argument("Missing population gradient cache slots.");
  auto const distinct =
      PrepareGradientSources(source_cells, count, fluid_moment, valid_cell);
  Storage cache;
  cache.reserve(distinct);
  auto const fluid_at = [&](CellIndex const& cell) -> VolumeMoment const& {
    int& slot = gradient_slot(cell);
    if (slot == -1) {
      if (cache.size() >= std::numeric_limits<int>::max()) {
        throw std::overflow_error("Population gradient cache is too large.");
      }
      cache.push_back(CheckedMoment(fluid_moment, cell));
      slot = static_cast<int>(cache.size() - 1);
    } else if (slot < 0 || static_cast<std::size_t>(slot) >= cache.size()) {
      throw std::invalid_argument("Invalid population gradient cache slot.");
    }
    return cache[slot];
  };
  return BuildGradientStencils(source_cells, distinct, valid_cell,
                               std::cref(fluid_at));
}
} // namespace detail

} // namespace lbm3d::preprocess

#endif
