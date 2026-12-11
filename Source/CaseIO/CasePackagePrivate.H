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
inline constexpr char const* case_version_v13 = "LBM3D_CASE_V13";
inline constexpr char const* case_version_v15 = "LBM3D_CASE_V15";
inline constexpr char const* case_version_v17 = "LBM3D_CASE_V17";

inline std::string RefinedSurfelDirectory(std::string const& directory,
                                          int level) {
  return directory + "/Level" + std::to_string(level);
}

inline bool IsSparseVersion(std::string const& version) {
  return version == case_version_v13 || version == case_version_v15 ||
         version == case_version_v17;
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
  for (int index = 0; index < boxes.size(); ++index) {
    amrex::Box const& box = boxes[index];
    for (int d = 0; d < 3; ++d) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          box.smallEnd(d) % 2 == 0 && box.bigEnd(d) % 2 != 0,
          "Refined child boxes must align with complete parent cells.");
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !sparse_layout ||
            parent_boxes.contains(amrex::grow(amrex::coarsen(box, 2), 2), true),
        "Sparse child box needs two valid parent cells on every side.");
  }
}

inline bool ContainsCell(amrex::Box const& box,
                         std::array<int, 3> const& cell) {
  return box.contains(amrex::IntVect(AMREX_D_DECL(cell[0], cell[1], cell[2])));
}

inline bool CoveredWithGuard(amrex::BoxArray const& boxes,
                             std::array<int, 3> const& cell, int width) {
  amrex::IntVect const index(AMREX_D_DECL(cell[0], cell[1], cell[2]));
  return boxes.contains(amrex::grow(amrex::Box(index, index), width), true);
}

inline void ValidateLevelFluidBoxes(
    amrex::BoxArray const& boxes, amrex::BoxArray const* covered_by_child,
    std::vector<SurfelBoxData> const& local_boxes, bool allow_directions) {
  for (SurfelBoxData const& box : local_boxes) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        box.box_id >= 0 && box.box_id < boxes.size(),
        "Fluid-volume record has an invalid box index.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        allow_directions || box.directions.empty(),
        "Coarse fluid-volume records must not contain Surfel directions.");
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

inline void
ValidateFinestSurfelSupport(amrex::BoxArray const& boxes,
                            std::vector<SurfelBoxData> const& local_boxes) {
  for (SurfelBoxData const& box : local_boxes) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        box.box_id >= 0 && box.box_id < boxes.size(),
        "Finest-level Surfel box index is invalid.");
    for (SurfelFluidCellData const& fluid : box.fluid_cells) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          ContainsCell(boxes[box.box_id], fluid.cell),
          "Surfel fluid cell must belong to its finest-level box.");
    }
    for (SurfelDirectionData const& direction : box.directions) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          ContainsCell(boxes[box.box_id], direction.surfel_cell) &&
              CoveredWithGuard(boxes, direction.surfel_cell, 2),
          "Surfel cell must stay within the finest-level patch.");
      for (SurfelOverlapData const& support : direction.supports) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            CoveredWithGuard(boxes, support.source_cell, 2),
            "Surfel support must stay inside finest-level coverage.");
      }
    }
  }
}

} // namespace lbm3d::case_io::detail

#endif
