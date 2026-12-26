#ifndef LBM3D_PREPROCESS_EB_SUBDIVISIONS_H_
#define LBM3D_PREPROCESS_EB_SUBDIVISIONS_H_

namespace lbm3d::preprocess {

// One transport cell spans n^3 EB2 subcells. The transport-only contract
// also admits n=1 for a reference grid, never for a surface input.
inline constexpr int eb_default_subdivisions = 4;
inline constexpr int eb_max_subdivisions = 8;
inline constexpr int eb_max_subcells =
    eb_max_subdivisions * eb_max_subdivisions * eb_max_subdivisions;

inline constexpr bool ValidEbSubdivisions(int n) noexcept {
  return n >= 2 && n <= eb_max_subdivisions && (n & (n - 1)) == 0;
}

} // namespace lbm3d::preprocess

#endif
