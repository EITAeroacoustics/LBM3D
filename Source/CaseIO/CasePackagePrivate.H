#ifndef LBM3D_CASE_PACKAGE_PRIVATE_H_
#define LBM3D_CASE_PACKAGE_PRIVATE_H_

#include "RefinementBoxLimits.H"

#include <CaseData.H>
#include <SurfelData.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_GpuDevice.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

namespace lbm3d::case_io::detail {

using namespace amrex;

inline constexpr char const* case_version_v4 = "LBM3D_CASE_V4";
inline constexpr char const* case_version_v6 = "LBM3D_CASE_V6";
inline constexpr char const* case_version_v7 = "LBM3D_CASE_V7";
inline constexpr char const* case_version_v8 = "LBM3D_CASE_V8";
inline constexpr char const* case_version_v10 = "LBM3D_CASE_V10";
inline constexpr char const* case_version_v11 = "LBM3D_CASE_V11";
inline constexpr char const* case_version_v12 = "LBM3D_CASE_V12";
inline constexpr char const* case_version_v13 = "LBM3D_CASE_V13";
inline constexpr char const* case_version_v14 = "LBM3D_CASE_V14";
inline constexpr int signature_bytes = 256;
inline constexpr int mapping_report_bytes = 2 * signature_bytes;

inline std::string RefinedSurfelDirectory(std::string const& directory,
                                          int level) {
  return directory + "/Level" + std::to_string(level);
}

inline bool IsSparseVersion(std::string const& version) {
  return version == case_version_v12 || version == case_version_v13 ||
         version == case_version_v14;
}

inline bool IsReflectedVersion(std::string const& version) {
  return version == case_version_v13 || version == case_version_v14;
}

inline void ValidateRefinedChildGeometry(Box const& coarse_region,
                                         BoxArray const& boxes,
                                         Box const& parent_region,
                                         BoxArray const& parent_boxes,
                                         bool sparse_layout) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      coarse_region.ok() && case_io::detail::CanRefineByTwo(coarse_region) &&
          amrex::grow(parent_region, -2).contains(coarse_region),
      "Refined region must fit integer index and point-count ranges and "
      "stay two cells inside its parent patch.");
  Box const child_region = amrex::refine(coarse_region, 2);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !boxes.empty() && boxes.isDisjoint() &&
          boxes.minimalBox() == child_region &&
          (sparse_layout || boxes.numPts() == child_region.numPts()),
      "Refined child boxes must be disjoint and match the declared bounds.");
  for (int index = 0; index < boxes.size(); ++index) {
    Box const& box = boxes[index];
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

inline bool HasSponge(BoundaryConditions const& boundary) {
  return boundary.inlet_sponge_width_cells > 0 ||
         boundary.outlet_sponge_width_cells > 0;
}

inline bool SpongeWidthsFit(BoundaryConditions const& boundary,
                            int domain_length, bool open_x) {
  return boundary.inlet_sponge_width_cells >= 0 &&
         boundary.outlet_sponge_width_cells >= 0 &&
         (open_x || !HasSponge(boundary)) &&
         std::int64_t{boundary.inlet_sponge_width_cells} +
                 boundary.outlet_sponge_width_cells <
             domain_length;
}

inline void ValidateOpenBoundaryParameters(BoundaryConditions const& boundary) {
  auto const& velocity = boundary.inlet_velocity;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(velocity[0]) && std::isfinite(velocity[1]) &&
          std::isfinite(velocity[2]) &&
          velocity[0] * velocity[0] + velocity[1] * velocity[1] +
                  velocity[2] * velocity[2] <
              0.09 &&
          std::isfinite(boundary.outlet_density) &&
          boundary.outlet_density > 0.0,
      "Open-boundary inlet velocity and outlet density must be finite, "
      "with |u|<0.3 and rho>0.");
}

inline bool ContainsCell(Box const& box, std::array<int, 3> const& cell) {
  return box.contains(IntVect(AMREX_D_DECL(cell[0], cell[1], cell[2])));
}

inline bool CoveredWithGuard(BoxArray const& boxes,
                             std::array<int, 3> const& cell, int width) {
  IntVect const index(AMREX_D_DECL(cell[0], cell[1], cell[2]));
  return boxes.contains(amrex::grow(Box(index, index), width), true);
}

inline void
ValidateLevelFluidBoxes(BoxArray const& boxes, BoxArray const* covered_by_child,
                        std::vector<SurfelBoxData> const& local_boxes,
                        bool allow_directions) {
  for (SurfelBoxData const& box : local_boxes) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        box.box_id >= 0 && box.box_id < boxes.size(),
        "Fluid-volume record has an invalid box index.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        allow_directions || box.directions.empty(),
        "Coarse fluid-volume records must not contain Surfel directions.");
    for (SurfelFluidCellData const& fluid : box.fluid_cells) {
      IntVect const cell(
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
ValidateFinestSurfelSupport(BoxArray const& boxes,
                            std::vector<SurfelBoxData> const& local_boxes,
                            bool sparse_layout = false) {
  Box const patch = boxes.minimalBox();
  Box const direct_interior = amrex::grow(patch, -2);
  Box const slot_interior = amrex::grow(patch, -1);
  for (SurfelBoxData const& box : local_boxes) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        box.box_id >= 0 && box.box_id < boxes.size(),
        "Finest-level Surfel box index is invalid.");
    for (SurfelFluidCellData const& fluid : box.fluid_cells) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          ContainsCell(boxes[box.box_id], fluid.cell) &&
              (sparse_layout || ContainsCell(direct_interior, fluid.cell)),
          "Surfel fluid cell needs two finest-level cells before the patch "
          "edge for direct transport.");
    }
    for (SurfelDirectionData const& direction : box.directions) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          ContainsCell(boxes[box.box_id], direction.surfel_cell) &&
              (sparse_layout
                   ? CoveredWithGuard(boxes, direction.surfel_cell, 2)
                   : ContainsCell(slot_interior, direction.surfel_cell)),
          "Surfel cell must stay within the finest-level patch.");
      for (SurfelOverlapData const& support : direction.supports) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            sparse_layout ? CoveredWithGuard(boxes, support.source_cell, 2)
                          : ContainsCell(slot_interior, support.source_cell),
            "Surfel support must stay inside finest-level coverage.");
      }
    }
  }
}

inline std::string CurrentRankSignature() {
  char host[MPI_MAX_PROCESSOR_NAME];
  int length = 0;
  BL_MPI_REQUIRE(MPI_Get_processor_name(host, &length));
  std::ostringstream text;
#ifdef AMREX_USE_GPU
  text << std::string(host, length) << '|' << Gpu::Device::deviceName() << '|'
       << Gpu::Device::devicePropMajor() << '.'
       << Gpu::Device::devicePropMinor() << '|' << Gpu::Device::totalGlobalMem()
       << '|';
  char const* visible = std::getenv("CUDA_VISIBLE_DEVICES");
  text << (visible == nullptr ? "unset" : visible) << '|'
       << Gpu::Device::deviceId();
#else
  text << std::string(host, length) << "|CPU|0.0|0";
#endif
  return text.str();
}

} // namespace lbm3d::case_io::detail

#endif
