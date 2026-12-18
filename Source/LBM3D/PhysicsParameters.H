#ifndef LBM3D_PHYSICS_PARAMETERS_H_
#define LBM3D_PHYSICS_PARAMETERS_H_
#include <cmath>
#include <optional>
namespace lbm3d {
// Host settings. Only the selected policy is captured on device.
struct RelaxationParameters {
  double cs = 0, filter_width_ratio = 1;
  double Coefficient() const { return cs * filter_width_ratio; }
  bool Valid() const {
    auto const c = Coefficient();
    return cs >= 0 && filter_width_ratio > 0 && std::isfinite(18 * c * c) &&
           std::isfinite(18 * (c * c)) && (cs == 0 || c * c > 0);
  }
};
struct WallLawParameters {
  double kappa = 0.4, intercept = 5.5;
  bool Valid() const {
    auto const factor = std::exp(-kappa * intercept);
    return kappa > 0 && std::isfinite(kappa) && factor > 0 &&
           std::isfinite(factor) && std::isfinite(kappa * factor) &&
           std::isfinite(720 / kappa);
  }
};
enum class WallReflection { SameCell, ShiftedCentered };
struct PlanarWallParameters {
  int layer;
  WallLawParameters law{};
  WallReflection reflection = WallReflection::SameCell;
};
struct PhysicsParameters {
  RelaxationParameters relaxation{};
  std::optional<PlanarWallParameters> planar_wall;
};
} // namespace lbm3d
#endif
