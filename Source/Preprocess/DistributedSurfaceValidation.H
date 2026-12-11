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

// First topology gate for a nonconvex STL. Checks finite facets, paired and
// oppositely oriented edges, one connected genus-zero shell, and positive
// signed volume and nonadjacent facet intersections. Adjacent-facet overlap
// remains a separate gate; this alone does not authorize cut-cell construction.
void ValidateDistributedClosedSurface(StlShard const& shard);

} // namespace lbm3d::preprocess

#endif
