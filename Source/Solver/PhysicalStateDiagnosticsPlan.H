#ifndef LBM3D_PHYSICAL_STATE_DIAGNOSTICS_PLAN_H_
#define LBM3D_PHYSICAL_STATE_DIAGNOSTICS_PLAN_H_

#include "PhysicalStateDiagnostics.H"

#include <vector>

namespace lbm3d {
class CoveredCellPlan;
class LBM3D;

namespace detail {

// Internal repeated-sampling path. Null coverage means all valid cells.
PhysicalStateCheck
CheckPhysicalStates(std::vector<LBM3D const*> const& levels,
                    std::vector<CoveredCellPlan const*> const& covered_plans);

} // namespace detail
} // namespace lbm3d

#endif
