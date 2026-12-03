#ifndef LBM3D_PREPROCESS_SURFEL_FLUID_CELLS_H_
#define LBM3D_PREPROCESS_SURFEL_FLUID_CELLS_H_

#include "SurfelGeneration.H"

namespace lbm3d::preprocess {

inline constexpr double fluid_zero_cutoff_fraction = 1.0e-12;

struct FluidCell {
  std::array<int, 3> cell;
  double volume;
  Point3 centroid;
};

// Return only cells containing solid volume. Full-fluid cells are implicit.
// The surface must be a closed, consistently outward-oriented convex mesh.
// A fully solid cell has volume zero and no fluid centroid.
std::vector<FluidCell>
BuildConvexFluidCells(std::vector<SurfaceTriangle> const& surface,
                      CellRegion const& region);

} // namespace lbm3d::preprocess

#endif
