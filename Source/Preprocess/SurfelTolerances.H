#ifndef LBM3D_PREPROCESS_SURFEL_TOLERANCES_H_
#define LBM3D_PREPROCESS_SURFEL_TOLERANCES_H_

namespace lbm3d::preprocess {

// Dimensionless geometric decisions made while constructing static Surfels.
// Defaults reproduce the validated package output. A case may override each
// value through the corresponding surfel.* preprocessing input.
struct SurfelTolerances {
  double clipping_fraction = 1.0e-12;
  double area_fraction = 1.0e-12;
  double grazing_fraction = 1.0e-12;
  double fluid_zero_fraction = 1.0e-12;
  double target_partition_fraction = 1.0e-10;
  // Allow binary STL's FP32 vertex rounding during local convexity checks.
  double binary_convexity_roundoff_factor = 1.0;
};

// Fixed FP64 roundoff guards are distinct from geometric resolution choices.
inline constexpr double surface_radius_guard_ulps = 128.0;
inline constexpr double convexity_guard_ulps = 64.0;
inline constexpr double reflection_plane_guard_ulps = 64.0;
inline constexpr double fluid_clip_guard_ulps = 64.0;
inline constexpr double fluid_volume_guard_ulps = 64.0;
inline constexpr double geometric_zero_epsilon_squared = 64.0;
inline constexpr double moment_reference_guard_ulps = 256.0;
inline constexpr double swept_partition_guard_ulps = 4096.0;
inline constexpr double target_partition_guard_ulps = 16.0;
inline constexpr double gradient_pivot_guard_ulps = 128.0;

} // namespace lbm3d::preprocess

#endif
