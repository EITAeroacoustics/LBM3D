#ifndef LBM3D_LATTICE_SHIFT_H_
#define LBM3D_LATTICE_SHIFT_H_
#include <D3Q19.H>
#include <AMReX_Geometry.H>
#include <cstdint>

namespace lbm3d {
// Shift a lattice index by sign * c[q], wrapping periodic axes. On
// nonperiodic escape return false and discard the partial output.
inline bool ShiftCell(std::array<int, 3> const& cell, int q, int sign,
                      amrex::Geometry const& geometry,
                      std::array<int, 3>& neighbor) {
  int const delta[3]{d3q19::cx[q], d3q19::cy[q], d3q19::cz[q]};
  auto const& domain = geometry.Domain();
  for (int axis = 0; axis < 3; ++axis) {
    std::int64_t coordinate =
        std::int64_t{cell[axis]} + std::int64_t{sign} * delta[axis];
    if (coordinate < domain.smallEnd(axis)) {
      if (!geometry.isPeriodic(axis)) {
        return false;
      }
      coordinate += domain.length(axis);
    } else if (coordinate > domain.bigEnd(axis)) {
      if (!geometry.isPeriodic(axis)) {
        return false;
      }
      coordinate -= domain.length(axis);
    }
    neighbor[axis] = static_cast<int>(coordinate);
  }
  return true;
}

} // namespace lbm3d
#endif
