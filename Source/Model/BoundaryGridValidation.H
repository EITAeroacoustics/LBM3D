#ifndef LBM3D_BOUNDARY_GRID_VALIDATION_H_
#define LBM3D_BOUNDARY_GRID_VALIDATION_H_

#include "BoundaryConditions.H"

#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>

namespace lbm3d {

inline bool BoundaryDomainValid(BoundaryConditions const& boundary,
                                amrex::Box const& domain) {
  for (int face = 0; face < 6; ++face) {
    auto const type = boundary.Face(face);
    if (IsOpenBoundary(type) &&
        domain.length(face / 2) < (IsExtrapolated(type) ? 3 : 2))
      return false;
  }
  return true;
}

// Extrapolation reads the adjacent interior cell from the same FAB.
inline bool BoundaryLayoutValid(BoundaryConditions const& boundary,
                                amrex::Box const& domain,
                                amrex::BoxArray const& boxes) {
  for (int face = 0; face < 6; ++face) {
    if (!IsExtrapolated(boundary.Face(face)))
      continue;
    int const axis = face / 2;
    int const plane = face % 2 ? domain.bigEnd(axis) : domain.smallEnd(axis);
    for (int index = 0; index < boxes.size(); ++index) {
      auto const& box = boxes[index];
      if (box.length(axis) < 2 && box.smallEnd(axis) == plane)
        return false;
    }
  }
  return true;
}

} // namespace lbm3d
#endif
