#ifndef LBM3D_STATE_METRICS_H_
#define LBM3D_STATE_METRICS_H_

#include <vector>

namespace lbm3d {
class LBM3D;
class CoveredCellPlan;

// Mean values use the level's valid cells, which may cover only part of its
// geometry domain. Composite physical metrics use ComputeCompositeMoments.
void PrintStateMetrics(LBM3D const& solver);
void ValidateFinalState(LBM3D const& solver);
// Check all physical levels with one MPI reduction, retaining the bad level.
void ValidateCompositeState(
    std::vector<LBM3D const*> const& levels,
    std::vector<CoveredCellPlan const*> const& covered_plans);

} // namespace lbm3d

#endif
