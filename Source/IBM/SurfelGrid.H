#ifndef LBM3D_IBM_SURFEL_GRID_H_
#define LBM3D_IBM_SURFEL_GRID_H_

#include <D3Q19.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>

#include <array>
#include <cstdint>

namespace lbm3d::ibm::detail {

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

inline int FindOwnerOfCell(std::array<int, 3> const& cell,
                           amrex::BoxArray const& boxes,
                           amrex::DistributionMapping const& mapping) {
  amrex::IntVect const index(AMREX_D_DECL(cell[0], cell[1], cell[2]));
  auto const intersections = boxes.intersections(amrex::Box(index, index));
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(intersections.size() <= 1,
                                   "Surfel valid grid boxes must not overlap.");
  return intersections.empty() ? -1 : mapping[intersections.front().first];
}

inline int OwnerOfCell(std::array<int, 3> const& cell,
                       amrex::BoxArray const& boxes,
                       amrex::DistributionMapping const& mapping) {
  int const owner = FindOwnerOfCell(cell, boxes, mapping);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      owner >= 0, "Surfel cell must lie in one valid grid box.");
  return owner;
}

} // namespace lbm3d::ibm::detail

#endif
