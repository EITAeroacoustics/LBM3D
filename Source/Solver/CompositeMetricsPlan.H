#ifndef LBM3D_COMPOSITE_METRICS_PLAN_H_
#define LBM3D_COMPOSITE_METRICS_PLAN_H_

#include "CompositeMetrics.H"

#include <vector>

namespace lbm3d {

class CoveredCellPlan;

namespace detail {

// Internal repeated-sampling path: each parent has a fixed coverage plan;
// the finest level has a null entry.
CompositeMoments ComputeCompositeMoments(
    std::vector<LBM3D const*> const& levels,
    std::vector<CoveredCellPlan const*> const& covered_plans);

} // namespace detail
} // namespace lbm3d

#endif
