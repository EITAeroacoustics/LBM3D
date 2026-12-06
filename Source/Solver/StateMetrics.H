#ifndef LBM3D_STATE_METRICS_H_
#define LBM3D_STATE_METRICS_H_

#include <AMReX_BoxArray.H>

namespace lbm3d {
class LBM3D;
}

namespace lbm3d {

// Mean values use the level's valid cells, which may cover only part of its
// geometry domain. Composite physical metrics use ComputeCompositeMoments.
void PrintStateMetrics(LBM3D const& solver);
void ValidateFinalState(LBM3D const& solver);
void ValidateFinalState(LBM3D const& solver,
                        amrex::BoxArray const& excluded_regions);

} // namespace lbm3d

#endif
