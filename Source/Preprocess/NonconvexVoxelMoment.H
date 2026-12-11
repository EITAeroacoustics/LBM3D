#ifndef LBM3D_PREPROCESS_NONCONVEX_VOXEL_MOMENT_H_
#define LBM3D_PREPROCESS_NONCONVEX_VOXEL_MOMENT_H_

#include "SurfelGeometry.H"

#include <functional>
#include <vector>

namespace lbm3d::preprocess {

// Research contract for a local cell cut by an outward-oriented closed
// surface. The triangles may be restricted to those intersecting the voxel.
// inside_solid must classify points one ULP inside the voxel at its upper-x
// face. The production preprocessor still needs batched block integration and
// fluid-connectivity checks before using this research implementation.
using SolidPointLocation = std::function<bool(Point3 const&)>;

// Collect the point-location queries needed by either moment calculation.
// Call collectively on a batch of voxels before invoking the moment routine.
std::vector<Point3>
NonconvexVoxelCapQueries(std::vector<Triangle> const& local_triangles,
                         VoxelBox const& voxel,
                         SurfelTolerances const& tolerances = {});

VolumeMoment
NonconvexSolidVoxelMoment(std::vector<Triangle> const& local_triangles,
                          VoxelBox const& voxel,
                          SolidPointLocation const& inside_solid,
                          SurfelTolerances const& tolerances = {});

VolumeMoment
NonconvexFluidVoxelMoment(std::vector<Triangle> const& local_triangles,
                          VoxelBox const& voxel,
                          SolidPointLocation const& inside_solid,
                          SurfelTolerances const& tolerances = {});

} // namespace lbm3d::preprocess

#endif
