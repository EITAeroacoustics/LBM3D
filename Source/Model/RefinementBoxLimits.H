#ifndef LBM3D_REFINEMENT_BOX_LIMITS_H_
#define LBM3D_REFINEMENT_BOX_LIMITS_H_

#include <AMReX.H>
#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>

#include <cstdint>
#include <limits>

namespace lbm3d::grid {

// Cell-centered boxes use int coordinates and lengths. The full logical
// volume must fit Long even when only sparse patches are allocated.
inline bool CanRefine(amrex::Box const& box, int ratio) {
  if (!box.ok() || !box.ixType().cellCentered() || ratio <= 0) {
    return false;
  }
  std::uint64_t volume = 1;
  auto const max_points =
      static_cast<std::uint64_t>(std::numeric_limits<amrex::Long>::max());
  for (int d = 0; d < 3; ++d) {
    auto const lo = ratio * std::int64_t(box.smallEnd(d));
    // Cell-centered refinement forms the exclusive upper end first.
    auto const end = ratio * (std::int64_t(box.bigEnd(d)) + 1);
    if (lo < std::numeric_limits<int>::min() ||
        end > std::numeric_limits<int>::max()) {
      return false;
    }
    auto const extent = static_cast<std::uint64_t>(end - lo);
    if (extent > std::numeric_limits<int>::max() ||
        volume > max_points / extent) {
      return false;
    }
    volume *= extent;
  }
  return true;
}

inline bool CanRefineByTwo(amrex::Box const& box) { return CanRefine(box, 2); }

// Both arguments use parent indices. Test the actual disjoint union,
// including holes, without expanding the bounding rectangle.
inline bool HasParentGuard(amrex::BoxArray const& parents,
                           amrex::BoxArray projected) {
  return !projected.empty() && parents.contains(projected.grow(2), true);
}

} // namespace lbm3d::grid

#endif
