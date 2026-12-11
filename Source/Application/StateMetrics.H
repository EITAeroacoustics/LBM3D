#ifndef LBM3D_STATE_METRICS_H_
#define LBM3D_STATE_METRICS_H_

namespace lbm3d {
class LBM3D;
class CompositeStateSampler;

// Mean values use the level's valid cells, which may cover only part of its
// geometry domain. Composite physical metrics use ComputeCompositeMoments.
void PrintStateMetrics(LBM3D const& solver);
void ValidateFinalState(LBM3D const& solver);
// Check all physical levels with one MPI reduction, retaining the bad level.
void ValidateCompositeState(CompositeStateSampler const& sampler);

} // namespace lbm3d

#endif
