#ifndef LBM3D_PREPROCESS_DISTRIBUTED_SURFACE_INTERSECTION_H_
#define LBM3D_PREPROCESS_DISTRIBUTED_SURFACE_INTERSECTION_H_

#include "StlSurface.H"

namespace lbm3d::preprocess {

// Route facets to spatial bins and reject nonadjacent contact or overlap
// beyond a shared vertex or edge. Collective over the STL shard communicator.
void ValidateDistributedSurfaceIntersections(StlShard const& shard,
                                             SurfaceBounds const& bounds);

// Reuse the global maximum axis span of any one facet from validation.
void ValidateDistributedSurfaceIntersections(StlShard const& shard,
                                             SurfaceBounds const& bounds,
                                             double maximum_span);

class RecordExchangeWorkspace;
void ValidateDistributedSurfaceIntersections(
    StlShard const& shard, SurfaceBounds const& bounds, double maximum_span,
    RecordExchangeWorkspace& all_ranks);

} // namespace lbm3d::preprocess

#endif
