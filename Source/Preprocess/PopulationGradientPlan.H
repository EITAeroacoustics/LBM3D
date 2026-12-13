#ifndef LBM3D_PREPROCESS_POPULATION_GRADIENT_PLAN_H_
#define LBM3D_PREPROCESS_POPULATION_GRADIENT_PLAN_H_

#include "SurfelTypes.H"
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

struct PopulationGradientNeighbor {
  CellIndex cell;
  Point3 coefficient;
};

struct PopulationGradientStencil {
  CellIndex source_cell;
  Point3 source_coefficient;
  std::vector<PopulationGradientNeighbor> neighbors;
};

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

} // namespace lbm3d::preprocess

#endif
