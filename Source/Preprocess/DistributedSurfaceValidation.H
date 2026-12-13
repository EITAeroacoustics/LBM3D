#ifndef LBM3D_PREPROCESS_DISTRIBUTED_SURFACE_VALIDATION_H_
#define LBM3D_PREPROCESS_DISTRIBUTED_SURFACE_VALIDATION_H_

#include "StlSurface.H"

namespace lbm3d::preprocess {

// Collective bounds of the distributed triangle shard.
SurfaceBounds
GlobalSurfaceBounds(std::vector<SurfaceTriangle> const& local_shard);

// Validate the STL before EB2 reconstruction. Checks finite facets, paired and
// oppositely oriented edges, one connected genus-zero shell, and positive
// signed volume, nonadjacent contact, and overlap beyond shared boundaries.
void ValidateDistributedClosedSurface(StlShard const& shard);

} // namespace lbm3d::preprocess

#endif
