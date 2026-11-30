#ifndef LBM3D_TGV3D_DIAGNOSTICS_H_
#define LBM3D_TGV3D_DIAGNOSTICS_H_

namespace lbm3d {
class LBM3D;
}

namespace tgv3d {

void PrintOnlineTgvMetrics(lbm3d::LBM3D const& solver);
void PrintTgvMetrics(lbm3d::LBM3D const& solver);
void PrintSummaries(lbm3d::LBM3D const& solver);

} // namespace tgv3d

#endif
