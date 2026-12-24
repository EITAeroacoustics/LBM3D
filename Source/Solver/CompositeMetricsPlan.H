#ifndef LBM3D_COMPOSITE_METRICS_PLAN_H_
#define LBM3D_COMPOSITE_METRICS_PLAN_H_

#include "CompositeMetrics.H"

#include "CoveredCellPlan.H"
#include <span>

namespace lbm3d {

namespace detail {

// Internal repeated-sampling path: each parent has a fixed coverage plan;
// the finest level has an empty plan.
CompositeMoments
ComputeCompositeMoments(std::vector<LBM3D const*> const& levels,
                        std::span<CoveredCellPlan const> covered_plans);

} // namespace detail
} // namespace lbm3d

#endif
