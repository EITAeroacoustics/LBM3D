#ifndef LBM3D_STATE_METRICS_H_
#define LBM3D_STATE_METRICS_H_

namespace lbm3d {
class LBM3D;
class CompositeStateSampler;
struct CompositeMoments;
struct MachPeak;

void PrintMachPeak(int step, double max_ma, MachPeak const& peak);

// Mean values use the level's valid cells, which may cover only part of its
// geometry domain. Composite physical metrics use ComputeCompositeMoments.
double PrintStateMetrics(LBM3D const& solver);
void ValidateFinalState(LBM3D const& solver);
// Use the integrals and extrema scan for validation. Locate failures on demand.
CompositeMoments CheckedCompositeMoments(CompositeStateSampler const& sampler);

} // namespace lbm3d

#endif
