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

// All ranks participate. Only ranks matching the global maximum nominate
// their finest matching level. A negative level means no local candidate.
MachPeak
LocateMachPeak(std::vector<LBM3D const*> const& levels,
               std::vector<CoveredCellPlan const*> const& covered_plans,
               int candidate, amrex::Real speed_sq);

} // namespace detail
} // namespace lbm3d

#endif
