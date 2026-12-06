#ifndef LBM3D_PREPROCESS_REFLECTED_TARGET_PLAN_H_
#define LBM3D_PREPROCESS_REFLECTED_TARGET_PLAN_H_

#include "SurfelGeometry.H"

#include <array>
#include <cstdint>
#include <functional>
#include <vector>

namespace lbm3d::preprocess {

using CellIndex = std::array<int, 3>;

// The first moment is measured from the source voxel's lower corner. This
// avoids subtracting large domain coordinates when direct volume is small.
struct SourceVolumeMoment {
  double volume = 0.0;
  Point3 first_moment{};
};

struct ReflectedTargetRoute {
  std::uint64_t triangle_id;
  CellIndex surfel_cell;
  CellIndex target_cell;
  SourceVolumeMoment source_moment;
};

struct ReflectedSourcePlan {
  CellIndex source_cell;
  int incoming_direction;
  CellIndex direct_target_cell;
  SourceVolumeMoment fluid;
  SourceVolumeMoment direct;
  std::vector<ReflectedTargetRoute> reflected;
};

using FluidCellMoment = std::function<VolumeMoment(CellIndex const&)>;
using ValidGridCell = std::function<bool(CellIndex const&)>;

} // namespace lbm3d::preprocess

#endif
