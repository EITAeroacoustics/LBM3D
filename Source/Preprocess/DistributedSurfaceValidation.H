#ifndef LBM3D_PREPROCESS_DISTRIBUTED_SURFACE_VALIDATION_H_
#define LBM3D_PREPROCESS_DISTRIBUTED_SURFACE_VALIDATION_H_

#include "StlSurface.H"

#include <AMReX_RealBox.H>

namespace lbm3d::preprocess {

// Validate the STL before EB2 reconstruction. Checks finite facets, paired and
// oppositely oriented edges, one connected genus-zero shell, and positive
// signed volume, nonadjacent contact, and overlap beyond shared boundaries.
// Return the collective bounds used for validation so EB2 can reuse them.
amrex::RealBox ValidateDistributedClosedSurface(StlShard const& shard);

// Reuse all-rank scratch across validation and EB surface reconstruction.
class RecordExchangeWorkspace;
amrex::RealBox
ValidateDistributedClosedSurface(StlShard const& shard,
                                 RecordExchangeWorkspace& all_ranks);

} // namespace lbm3d::preprocess

#endif
