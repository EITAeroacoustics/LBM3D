#ifndef LBM3D_NUMERICAL_MODEL_H_
#define LBM3D_NUMERICAL_MODEL_H_

namespace lbm3d {
// Shared by both executables. Storage schema numbers never identify a seam.
struct NumericalModel {
  static constexpr char const* kinetic = "D3Q19 BGK EQ3 AA dimensionless";
  static constexpr char const* refinement = "coarse_fine=chen2006_v1";
  static constexpr char const* planar_wall =
      "spalding=v1 kappa=0.4 B=5.5 sample=old_center layer=";
  static constexpr char const* eb_wall =
      "eb_spalding=v2 kappa=0.4 B=5.5 sample=eb2_old pressure=sample_rho";
};
} // namespace lbm3d
#endif
