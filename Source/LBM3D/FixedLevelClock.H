#ifndef LBM3D_FIXED_LEVEL_CLOCK_H_
#define LBM3D_FIXED_LEVEL_CLOCK_H_

#include <AMReX.H>
#include <cstdint>
#include <limits>

namespace lbm3d::detail {

// Each fixed child takes two steps per parent step. Count levels from zero,
// but pass the number of levels (including L0) to MaxCoarseStep.
inline constexpr int max_clock_levels = std::numeric_limits<int>::digits;

constexpr int Substeps(int level) {
  if (level < 0 || level >= max_clock_levels)
    amrex::Abort("Invalid fixed hierarchy clock.");
  return 1 << level;
}

// Compare in wide arithmetic before narrowing to the solver's int counter.
constexpr std::int64_t LevelStep(int coarse_step, int level) {
  return std::int64_t{coarse_step} * Substeps(level);
}

constexpr int MaxCoarseStep(int levels) {
  if (levels < 1 || levels > max_clock_levels)
    amrex::Abort("Invalid fixed hierarchy clock.");
  return std::numeric_limits<int>::max() / Substeps(levels - 1);
}

} // namespace lbm3d::detail

#endif
