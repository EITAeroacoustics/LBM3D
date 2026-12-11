#ifndef LBM3D_BOUNDARY_GRID_VALIDATION_H_
#define LBM3D_BOUNDARY_GRID_VALIDATION_H_

#include "BoundaryConditions.H"

#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>

namespace lbm3d {

// X extrapolation needs an interior cell; y/z far-field only needs two
// distinct boundary cells because it fills incoming links directly.
inline bool BoundaryDomainValid(BoundaryConditions const& boundary,
                                amrex::Box const& domain) {
  for (int axis = 0; axis < 3; ++axis) {
    bool const open =
        IsOpenBoundary(boundary.lo[axis]) || IsOpenBoundary(boundary.hi[axis]);
    if (open && domain.length(axis) < (axis == 0 ? 3 : 2)) {
      return false;
    }
  }
  return true;
}

// X extrapolation reads the adjacent interior cell from the same FAB.
// Transverse far-field faces do not impose a minimum FAB thickness.
inline bool BoundaryLayoutValid(BoundaryConditions const& boundary,
                                amrex::Box const& domain,
                                amrex::BoxArray const& boxes) {
  if (!IsOpenBoundary(boundary.lo[0]) && !IsOpenBoundary(boundary.hi[0])) {
    return true;
  }
  for (int box_index = 0; box_index < boxes.size(); ++box_index) {
    amrex::Box const& box = boxes[box_index];
    if ((box.smallEnd(0) == domain.smallEnd(0) ||
         box.bigEnd(0) == domain.bigEnd(0)) &&
        box.length(0) < 2) {
      return false;
    }
  }
  return true;
}

} // namespace lbm3d

#endif
