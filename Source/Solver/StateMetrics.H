#ifndef LBM3D_STATE_METRICS_H_
#define LBM3D_STATE_METRICS_H_

namespace lbm3d {
class LBM3D;
}

namespace lbm3d {

void PrintStateMetrics(LBM3D const& solver);
void ValidateFinalState(LBM3D const& solver);

} // namespace lbm3d

#endif
