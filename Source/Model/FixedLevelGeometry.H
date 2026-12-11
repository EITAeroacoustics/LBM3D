#ifndef LBM3D_FIXED_LEVEL_GEOMETRY_H_
#define LBM3D_FIXED_LEVEL_GEOMETRY_H_

#include "RefinementBoxLimits.H"

#include <AMReX_Geometry.H>
#include <AMReX_RealBox.H>

#include <array>

namespace lbm3d::grid {

// Fixed 2:1 levels share the base level's physical domain and periodicity.
inline amrex::Geometry
MakeFixedLevelGeometry(amrex::Geometry const& base_geometry, int level) {
  amrex::Box domain = base_geometry.Domain();
  for (int child = 0; child < level; ++child) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        CanRefineByTwo(domain),
        "Fixed level geometry exceeds AMReX index or point-count range.");
    domain.refine(2);
  }
  std::array<amrex::Real, 3> prob_lo;
  std::array<amrex::Real, 3> prob_hi;
  amrex::Array<int, 3> periodic{};
  for (int axis = 0; axis < 3; ++axis) {
    prob_lo[axis] = base_geometry.ProbLo(axis);
    prob_hi[axis] = base_geometry.ProbHi(axis);
    periodic[axis] = base_geometry.isPeriodic(axis);
  }
  return {domain, amrex::RealBox(prob_lo, prob_hi), 0, periodic};
}

} // namespace lbm3d::grid

#endif
