#ifndef LBM3D_PREPROCESS_SURFEL_FLUID_CELLS_H_
#define LBM3D_PREPROCESS_SURFEL_FLUID_CELLS_H_

#include "SurfelGeneration.H"

#include <memory>
#include <vector>

namespace lbm3d::preprocess {

struct FluidCell {
  std::array<int, 3> cell;
  double volume;
  Point3 centroid;
};

// Return only cells containing solid volume. Full-fluid cells are implicit.
// The surface must be a closed, outward-oriented convex mesh. A fully solid
// cell has volume zero and no fluid centroid. Prepared geometry is immutable
// and can be shared by CPU workers processing boxes at the same cell size.
// The input surface must outlive this object; geometry is referenced in ID
// order rather than copied for every level.
class PreparedConvexSurface {
public:
  PreparedConvexSurface(std::vector<SurfaceTriangle> const& local_planes,
                        SurfaceBounds const& global_bounds,
                        Point3 const& cell_size,
                        SurfelTolerances const& tolerances = {});
  PreparedConvexSurface(std::vector<SurfaceTriangle>&&, SurfaceBounds const&,
                        Point3 const&, SurfelTolerances const& = {}) = delete;
  ~PreparedConvexSurface();

  std::vector<FluidCell> BuildCells(CellRegion const& region) const;

private:
  struct Data;
  std::unique_ptr<Data> m_data;
};

} // namespace lbm3d::preprocess

#endif
