#ifndef LBM3D_CASE_PACKAGE_PRIVATE_H_
#define LBM3D_CASE_PACKAGE_PRIVATE_H_

#include "RefinementBoxLimits.H"

#include <SurfelData.H>

#include <AMReX.H>
#include <AMReX_Box.H>
#include <AMReX_BoxArray.H>
#include <AMReX_IntVect.H>

#include <array>
#include <string>
#include <vector>

namespace lbm3d::case_io::detail {

inline constexpr char const* case_version_v4 = "LBM3D_CASE_V4";
inline constexpr char const* case_version_v7 = "LBM3D_CASE_V7";
inline constexpr char const* case_version_v9 = "LBM3D_CASE_V9";
inline constexpr char const* case_version_v10 = "LBM3D_CASE_V10";
inline constexpr char const* case_version_v17 = "LBM3D_CASE_V17";
inline constexpr char const* case_version_v19 = "LBM3D_CASE_V19";
inline constexpr char const* case_version_v20 = "LBM3D_CASE_V20";

inline std::string RefinedSurfelDirectory(std::string const& directory,
                                          int level) {
  return directory + "/Level" + std::to_string(level);
}

inline bool IsSparseVersion(std::string const& version) {
  return version == case_version_v17 || version == case_version_v20;
}

inline void ValidateRefinedChildGeometry(amrex::Box const& coarse_region,
                                         amrex::BoxArray const& boxes,
                                         amrex::Box const& parent_region,
                                         amrex::BoxArray const& parent_boxes,
                                         bool sparse_layout) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      grid::CanRefineByTwo(coarse_region) &&
          amrex::grow(parent_region, -2).contains(coarse_region),
      "Refined region must fit integer index and point-count ranges and "
      "stay two cells inside its parent patch.");
  amrex::Box const child_region = amrex::refine(coarse_region, 2);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !boxes.empty() && boxes.isDisjoint() &&
          boxes.minimalBox() == child_region &&
          (sparse_layout || boxes.numPts() == child_region.numPts()),
      "Refined child boxes must be disjoint and match the declared bounds.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      boxes.coarsenable(2),
      "Refined child boxes must align with complete parent cells.");
  if (sparse_layout) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        grid::HasParentGuard(parent_boxes, amrex::coarsen(boxes, 2)),
        "Sparse child box needs two valid parent cells on every side.");
  }
}

inline void
ValidateLevelFluidBoxes(amrex::BoxArray const& boxes,
                        amrex::BoxArray const* covered_by_child,
                        std::vector<SurfelBoxData> const& local_boxes) {
  for (SurfelBoxData const& box : local_boxes) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        box.box_id >= 0 && box.box_id < boxes.size(),
        "Fluid-volume record has an invalid box index.");
    for (SurfelFluidCellData const& fluid : box.fluid_cells) {
      amrex::IntVect const cell(
          AMREX_D_DECL(fluid.cell[0], fluid.cell[1], fluid.cell[2]));
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          boxes[box.box_id].contains(cell) &&
              (covered_by_child == nullptr ||
               !covered_by_child->contains(cell)),
          "Fluid-volume record must belong to an effective cell in its box.");
    }
  }
}

} // namespace lbm3d::case_io::detail

#endif
