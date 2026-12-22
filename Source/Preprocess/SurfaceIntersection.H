#ifndef LBM3D_PREPROCESS_SURFACE_INTERSECTION_H_
#define LBM3D_PREPROCESS_SURFACE_INTERSECTION_H_

#include "SurfelTypes.H"
#include <AMReX_RealBox.H>
#include <algorithm>

namespace lbm3d::preprocess {

// Keep the closed bounds in the coordinates supplied by the caller.
// A face parallel to a coordinate plane has zero width along its normal.
inline amrex::RealBox FacetBounds(Triangle const& face) noexcept {
  auto const& v = face.vertices;
  Point3 lo, hi;
  for (int d = 0; d < 3; ++d) {
    lo[d] = std::min({v[0][d], v[1][d], v[2][d]});
    hi[d] = std::max({v[0][d], v[1][d], v[2][d]});
  }
  return {lo.data(), hi.data()};
}

inline double MaxFacetSpan(amrex::RealBox const& bounds) noexcept {
  return std::max({bounds.length(0), bounds.length(1), bounds.length(2)});
}

// A closed mesh permits neighboring facets to meet only at their shared
// vertex or edge. Detect other contact or overlap, including coplanar folds.
// The bin sweep has already checked the closed bounds.
bool FacetConflictInOverlappingBounds(Triangle const& a, Triangle const& b);

inline bool TrianglesOverlapBeyondSharedBoundary(Triangle const& a,
                                                 Triangle const& b) {
  return FacetBounds(a).intersects(FacetBounds(b)) &&
         FacetConflictInOverlappingBounds(a, b);
}

} // namespace lbm3d::preprocess

#endif
