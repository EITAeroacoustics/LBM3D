#ifndef LBM3D_CHECKED_REFINEMENT_H_
#define LBM3D_CHECKED_REFINEMENT_H_

#include <RefinementBoxLimits.H>

namespace lbm3d::detail {

// The fixed hierarchy also accepts SDK geometries without a case package.
// Validate before AMReX scales either endpoint or computes a point count.
inline amrex::Box CheckedFineDomain(amrex::Box const& parent) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      grid::CanRefineByTwo(parent),
      "Fixed 2:1 refinement exceeds AMReX index or point-count range.");
  return amrex::refine(parent, 2);
}

} // namespace lbm3d::detail

#endif
