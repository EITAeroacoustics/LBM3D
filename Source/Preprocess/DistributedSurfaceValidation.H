#ifndef LBM3D_PREPROCESS_DISTRIBUTED_SURFACE_VALIDATION_H_
#define LBM3D_PREPROCESS_DISTRIBUTED_SURFACE_VALIDATION_H_

#include "StlSurface.H"
#include "SurfelTolerances.H"

namespace lbm3d::preprocess {

// Collective bounds of the distributed triangle shard.
SurfaceBounds
GlobalSurfaceBounds(std::vector<SurfaceTriangle> const& local_shard);

// Collective validation of a closed, outward-facing, connected convex STL.
// Edge and vertex records are hashed to owners; no rank gathers the mesh.
void ValidateDistributedConvexSurface(StlShard const& shard,
                                      SurfelTolerances const& tolerances = {});

} // namespace lbm3d::preprocess

#endif
