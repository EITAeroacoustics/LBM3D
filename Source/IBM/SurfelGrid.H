#ifndef LBM3D_IBM_SURFEL_GRID_H_
#define LBM3D_IBM_SURFEL_GRID_H_

#include <GridQuery.H>
#include <LatticeShift.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>

#include <array>
#include <cstdint>

namespace lbm3d::ibm::detail {

using lbm3d::ShiftCell;

inline int FindOwnerOfCell(std::array<int, 3> const& cell,
                           amrex::BoxArray const& boxes,
                           amrex::DistributionMapping const& mapping) {
  return grid::CellLookup(boxes).FindOwner(cell, mapping);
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
