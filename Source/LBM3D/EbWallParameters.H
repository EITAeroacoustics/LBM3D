#ifndef LBM3D_EB_WALL_PARAMETERS_H_
#define LBM3D_EB_WALL_PARAMETERS_H_
#include <PhysicsParameters.H>
namespace lbm3d {
// Immutable host/device values for a stationary V24 wall. The inner law is
// also used for the pressure-gradient transition at y+ in [5,35].
struct EbWallParameters {
  double height = 1.;
  WallLawParameters inner{};
  bool pge = false;
  WallLawParameters logarithmic{.41, 5.};
  bool Valid() const {
    return height > 0 && height <= 2 && inner.Valid() &&
           (!pge ||
            (logarithmic.kappa > 0 && std::isfinite(logarithmic.kappa) &&
             std::isfinite(logarithmic.intercept) &&
             std::isfinite(logarithmic.kappa * logarithmic.intercept)));
  }
};
} // namespace lbm3d
#endif
