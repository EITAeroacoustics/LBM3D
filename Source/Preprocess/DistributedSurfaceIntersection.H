#ifndef LBM3D_PREPROCESS_DISTRIBUTED_SURFACE_INTERSECTION_H_
#define LBM3D_PREPROCESS_DISTRIBUTED_SURFACE_INTERSECTION_H_

#include "StlSurface.H"

namespace lbm3d::preprocess {

// Route facets to spatial bins and reject contact between facets without
// common vertices. Collective over the STL shard communicator.
void ValidateDistributedNonadjacentIntersections(StlShard const& shard,
                                                 SurfaceBounds const& bounds);

} // namespace lbm3d::preprocess

#endif
