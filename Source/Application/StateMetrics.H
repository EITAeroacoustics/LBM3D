#ifndef LBM3D_STATE_METRICS_H_
#define LBM3D_STATE_METRICS_H_

#include <cstddef>

namespace lbm3d {
class LBM3D;
class FixedHierarchyDriver;
class CompositeStateSampler;
struct CompositeMoments;
struct MachPeak;

// Rank-local payloads are already included in arena accounting.
struct LevelPayload {
  std::size_t device = 0, pinned = 0, reserved_device = 0, reserved_pinned = 0;
};
LevelPayload PrintLevelStorage(LBM3D const& solver, int level,
                               FixedHierarchyDriver const* hierarchy,
                               bool report);

void PrintMachPeak(int step, double max_ma, MachPeak const& peak);

// Mean values use the level's valid cells, which may cover only part of its
// geometry domain. Composite physical metrics use ComputeCompositeMoments.
double PrintStateMetrics(LBM3D const& solver);
void ValidateFinalState(LBM3D const& solver);
// Use the integrals and extrema scan for validation. Locate failures on demand.
CompositeMoments CheckedCompositeMoments(CompositeStateSampler const& sampler);

} // namespace lbm3d

#endif
