#ifndef LBM3D_PREPROCESS_POPULATION_GRADIENT_PLAN_H_
#define LBM3D_PREPROCESS_POPULATION_GRADIENT_PLAN_H_

#include "SurfelTypes.H"
#include <ReflectedTransportData.H>

#include <functional>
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

} // namespace lbm3d::preprocess

#endif
