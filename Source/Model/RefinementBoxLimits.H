#ifndef LBM3D_REFINEMENT_BOX_LIMITS_H_
#define LBM3D_REFINEMENT_BOX_LIMITS_H_

#include <AMReX.H>
#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>

#include <cstdint>
#include <limits>

namespace lbm3d::grid {

// AMReX stores box indices as int and point counts as Long.
inline bool CanRefineByTwo(amrex::Box const& box) {
  if (!box.ok()) {
    return false;
  }
  std::uint64_t volume = 1;
  auto const max_points =
      static_cast<std::uint64_t>(std::numeric_limits<amrex::Long>::max());
  for (int d = 0; d < 3; ++d) {
    std::int64_t const lo = 2 * static_cast<std::int64_t>(box.smallEnd(d));
    std::int64_t const hi = 2 * static_cast<std::int64_t>(box.bigEnd(d)) + 1;
    if (lo < std::numeric_limits<int>::min() ||
        lo > std::numeric_limits<int>::max() ||
        hi < std::numeric_limits<int>::min() ||
        hi > std::numeric_limits<int>::max()) {
      return false;
    }
    auto const extent = static_cast<std::uint64_t>(hi - lo + 1);
    if (volume > max_points / extent) {
      return false;
    }
    volume *= extent;
  }
  return true;
}

// Both arguments use parent indices. Test the actual disjoint union,
// including holes, without expanding the bounding rectangle.
inline bool HasParentGuard(amrex::BoxArray const& parents,
                           amrex::BoxArray projected) {
  return !projected.empty() && parents.contains(projected.grow(2), true);
}

} // namespace lbm3d::grid

#endif
