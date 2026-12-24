#ifndef LBM3D_PHYSICAL_STATE_DIAGNOSTICS_PLAN_H_
#define LBM3D_PHYSICAL_STATE_DIAGNOSTICS_PLAN_H_

#include "PhysicalStateDiagnostics.H"

#include "CoveredCellPlan.H"
#include <span>

namespace lbm3d {
class LBM3D;

namespace detail {

// Internal repeated-sampling path. Omit coverage to check even the covered
// parent cells.
PhysicalStateCheck
CheckPhysicalStates(std::span<LBM3D const* const> levels,
                    std::span<CoveredCellPlan const> covered_plans = {});

// All ranks participate. Only ranks matching the global maximum nominate
// their finest matching level. A negative level means no local candidate.
MachPeak LocateMachPeak(std::span<LBM3D const* const> levels,
                        std::span<CoveredCellPlan const> covered_plans,
                        int candidate, amrex::Real speed_sq);

} // namespace detail
} // namespace lbm3d

#endif
