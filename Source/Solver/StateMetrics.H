#ifndef LBM3D_STATE_METRICS_H_
#define LBM3D_STATE_METRICS_H_

#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>

namespace lbm3d {
class LBM3D;
}

namespace lbm3d {

void PrintStateMetrics(LBM3D const& solver);
void ValidateFinalState(LBM3D const& solver,
                        amrex::Box const* excluded_region = nullptr,
                        bool require_positive_populations = false);
void ValidateFinalState(LBM3D const& solver,
                        amrex::BoxArray const& excluded_regions,
                        bool require_positive_populations);

} // namespace lbm3d

#endif
