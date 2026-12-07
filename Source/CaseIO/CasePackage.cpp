#include "CasePackage.H"
#include "MemoryInputBuffer.H"
#include "ReflectedTransportPackage.H"
#include "SurfelPackage.H"

#include <AMReX_GpuDevice.H>
#include <AMReX_Math.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_VisMF.H>

#include <mpi.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <istream>
#include <limits>
#include <sstream>
#include <vector>

using namespace amrex;

namespace lbm3d {

namespace {

constexpr char const* case_version_v4 = "LBM3D_CASE_V4";
constexpr char const* case_version_v6 = "LBM3D_CASE_V6";
constexpr char const* case_version_v7 = "LBM3D_CASE_V7";
constexpr char const* case_version_v8 = "LBM3D_CASE_V8";
constexpr char const* case_version_v10 = "LBM3D_CASE_V10";
constexpr char const* case_version_v11 = "LBM3D_CASE_V11";
constexpr char const* case_version_v12 = "LBM3D_CASE_V12";
constexpr char const* case_version_v13 = "LBM3D_CASE_V13";
constexpr char const* case_version_v14 = "LBM3D_CASE_V14";
constexpr int signature_bytes = 256;
constexpr int mapping_report_bytes = 2 * signature_bytes;

void WriteCompleteMarker(std::string const& directory, char const* version) {
  std::string const temporary = directory + "/Complete.tmp";
  std::ofstream complete(temporary);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(complete.good(),
                                   "Could not write case package Complete.");
  complete << version << '\n';
  complete.close();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(complete.good(),
                                   "Could not finish case package Complete.");
  std::filesystem::rename(temporary, directory + "/Complete");
}

std::string RefinedSurfelDirectory(std::string const& directory, int level) {
  return directory + "/Level" + std::to_string(level);
}

bool IsSparseVersion(std::string const& version) {
  return version == case_version_v12 || version == case_version_v13 ||
         version == case_version_v14;
}

bool IsReflectedVersion(std::string const& version) {
  return version == case_version_v13 || version == case_version_v14;
}

bool HasSponge(BoundaryConditions const& boundary) {
  return boundary.inlet_sponge_width_cells > 0 ||
         boundary.outlet_sponge_width_cells > 0;
}

bool SpongeWidthsFit(BoundaryConditions const& boundary, int domain_length,
                     bool open_x) {
  return boundary.inlet_sponge_width_cells >= 0 &&
         boundary.outlet_sponge_width_cells >= 0 &&
         (open_x || !HasSponge(boundary)) &&
         std::int64_t{boundary.inlet_sponge_width_cells} +
                 boundary.outlet_sponge_width_cells <
             domain_length;
}

void ValidateOpenBoundaryParameters(BoundaryConditions const& boundary) {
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

bool ContainsCell(Box const& box, std::array<int, 3> const& cell) {
  return box.contains(IntVect(AMREX_D_DECL(cell[0], cell[1], cell[2])));
}

bool CoveredWithGuard(BoxArray const& boxes, std::array<int, 3> const& cell,
                      int width) {
  IntVect const index(AMREX_D_DECL(cell[0], cell[1], cell[2]));
  return boxes.contains(amrex::grow(Box(index, index), width), true);
}

void ValidateLevelFluidBoxes(BoxArray const& boxes,
                             BoxArray const* covered_by_child,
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

void ValidateFinestSurfelSupport(BoxArray const& boxes,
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

std::string CurrentRankSignature() {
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

void ValidateInitialMacros(MultiFab const& macro_field) {
  auto const fields = macro_field.const_arrays();
  Long invalid_cells = ParReduce(
      TypeList<ReduceOpSum>{}, TypeList<Long>{}, macro_field, IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> GpuTuple<Long> {
        auto const& field = fields[box];
        bool const valid = Math::isfinite(field(i, j, k, 0)) &&
                           field(i, j, k, 0) > 0.0 &&
                           Math::isfinite(field(i, j, k, 1)) &&
                           Math::isfinite(field(i, j, k, 2)) &&
                           Math::isfinite(field(i, j, k, 3));
        return {valid ? Long(0) : Long(1)};
      });
  ParallelDescriptor::ReduceLongSum(invalid_cells);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      invalid_cells == 0,
      "Initial macro field has nonfinite values or nonpositive density.");
}

bool CanRefineByTwo(Box const& box) {
  if (!box.ok()) {
    return false;
  }
  std::uint64_t volume = 1;
  auto const max_points =
      static_cast<std::uint64_t>(std::numeric_limits<amrex::Long>::max());
  for (int d = 0; d < 3; ++d) {
    std::int64_t const lo = 2 * static_cast<std::int64_t>(box.smallEnd(d));
    std::int64_t const hi = 2 * static_cast<std::int64_t>(box.bigEnd(d)) + 1;
    if (lo < std::numeric_limits<int>::min() ||
        lo > std::numeric_limits<int>::max() ||
        hi < std::numeric_limits<int>::min() ||
        hi > std::numeric_limits<int>::max()) {
      return false;
    }
    auto const extent = static_cast<std::uint64_t>(hi - lo + 1);
    if (volume > max_points / extent) {
      return false;
    }
    volume *= extent;
  }
  return true;
}

} // namespace

static void WriteCasePackageImpl(
    std::string const& directory, Geometry const& geom,
    MultiFab const& macro_field, BoundaryConditions const& boundary,
    BodyForce const& uniform_body_force, IntVect const& blocking_factor,
    IntVect const& max_grid_size, bool save_mapping,
    std::vector<SurfelBoxData> const* local_surfels,
    unsigned surfel_write_threads) {
  bool const open_boundary =
      boundary.lo[0] == BoundaryCondition::VelocityInlet &&
      boundary.hi[0] == BoundaryCondition::PressureOutlet;
  for (int d = 0; d < 3; ++d) {
    bool const periodic = boundary.lo[d] == BoundaryCondition::Periodic &&
                          boundary.hi[d] == BoundaryCondition::Periodic;
    bool const walls = boundary.lo[d] == BoundaryCondition::NoSlipWall &&
                       boundary.hi[d] == BoundaryCondition::NoSlipWall;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        periodic == geom.isPeriodic(d) &&
            (periodic || walls || (d == 0 && open_boundary)) &&
            (!open_boundary || d == 0 || periodic),
        "Single-level boundary must pair periodic faces or no-slip walls, "
        "or use x-low velocity inlet and x-high pressure outlet with "
        "periodic y/z; geometry.is_periodic must match.");
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(uniform_body_force.x) &&
          std::isfinite(uniform_body_force.y) &&
          std::isfinite(uniform_body_force.z) &&
          (!open_boundary ||
           (uniform_body_force.x == 0.0 && uniform_body_force.y == 0.0 &&
            uniform_body_force.z == 0.0)),
      "Single-level body force must be finite; open boundaries require "
      "zero force.");
  if (open_boundary) {
    ValidateOpenBoundaryParameters(boundary);
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      SpongeWidthsFit(boundary, geom.Domain().length(0), open_boundary) &&
          boundary.inlet_sponge_width_cells ==
              boundary.outlet_sponge_width_cells,
      "Single-level packages require matching inlet and outlet sponge "
      "widths that fit the x-open domain.");
  char const* version =
      local_surfels == nullptr ? case_version_v4 : case_version_v6;
  if (open_boundary) {
    version = HasSponge(boundary) ? case_version_v8 : case_version_v7;
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      macro_field.nComp() == 4 && macro_field.nGrow() == 0,
      "Case package requires four valid-only macro fields.");
  auto const& base_boxes = macro_field.boxArray();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !base_boxes.empty() && base_boxes.isDisjoint() &&
          base_boxes.minimalBox() == geom.Domain() &&
          base_boxes.numPts() == geom.Domain().numPts(),
      "Single-level case boxes must cover the complete geometry domain.");
  ValidateInitialMacros(macro_field);
  int const ranks = ParallelDescriptor::NProcs();
  std::vector<char> local_signature(signature_bytes, '\0');
  std::vector<char> signatures;
  if (save_mapping) {
    std::string const signature = CurrentRankSignature();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        signature.size() < signature_bytes,
        "Rank hardware signature exceeds package field size.");
    std::copy(signature.begin(), signature.end(), local_signature.begin());
    if (ParallelDescriptor::IOProcessor()) {
      signatures.resize(static_cast<std::size_t>(ranks) * signature_bytes);
    }
    ParallelDescriptor::Gather(local_signature.data(), signature_bytes,
                               signatures.data(), signature_bytes,
                               ParallelDescriptor::IOProcessorNumber());
  }

  if (ParallelDescriptor::IOProcessor()) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::filesystem::create_directories(directory),
        "Case package output directory must not already exist.");
  }
  ParallelDescriptor::Barrier();
  VisMF::Write(macro_field, directory + "/InitialMacros");
  if (local_surfels != nullptr) {
    WriteSurfelBoxes(directory, macro_field.boxArray(),
                     macro_field.DistributionMap(), *local_surfels,
                     surfel_write_threads);
  }

  ParallelDescriptor::Barrier();
  if (ParallelDescriptor::IOProcessor()) {
    std::ofstream header(directory + "/Header");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(header.good(),
                                     "Could not write case package Header.");
    header << std::setprecision(17) << version << '\n';
    header << "dimensionless\n";
    for (int d = 0; d < 3; ++d) {
      header << static_cast<int>(boundary.lo[d]) << ' '
             << static_cast<int>(boundary.hi[d]) << ' ';
    }
    header << '\n'
           << uniform_body_force.x << ' ' << uniform_body_force.y << ' '
           << uniform_body_force.z << '\n';
    if (open_boundary) {
      header << (local_surfels != nullptr) << ' ' << boundary.inlet_velocity[0]
             << ' ' << boundary.inlet_velocity[1] << ' '
             << boundary.inlet_velocity[2] << ' ' << boundary.outlet_density
             << '\n';
      if (version == case_version_v8) {
        header << boundary.inlet_sponge_width_cells << '\n';
      }
    }
    for (int d = 0; d < 3; ++d) {
      header << geom.ProbLo(d) << ' ' << geom.ProbHi(d) << ' ';
    }
    header << '\n';
    for (int d = 0; d < 3; ++d) {
      header << blocking_factor[d] << ' ' << max_grid_size[d] << ' ';
    }
    header << '\n';
    macro_field.boxArray().writeOn(header);
    header << '\n' << (save_mapping ? ranks : 0) << '\n';
    if (save_mapping) {
      for (int owner : macro_field.DistributionMap().ProcessorMap()) {
        header << owner << ' ';
      }
      header << '\n';
      for (int r = 0; r < ranks; ++r) {
        header << std::quoted(std::string(signatures.data() +
                                          static_cast<std::size_t>(r) *
                                              signature_bytes))
               << '\n';
      }
    }
    header.close();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        header.good(), "Could not finish writing case package Header.");
    WriteCompleteMarker(directory, version);
  }
  ParallelDescriptor::Barrier();
}

void WriteCasePackage(std::string const& directory, Geometry const& geom,
                      MultiFab const& macro_field,
                      BoundaryConditions const& boundary,
                      BodyForce const& uniform_body_force,
                      IntVect const& blocking_factor,
                      IntVect const& max_grid_size, bool save_mapping) {
  WriteCasePackageImpl(directory, geom, macro_field, boundary,
                       uniform_body_force, blocking_factor, max_grid_size,
                       save_mapping, nullptr, 1);
}

void WriteSurfelCasePackage(std::string const& directory, Geometry const& geom,
                            MultiFab const& macro_field,
                            BoundaryConditions const& boundary,
                            BodyForce const& uniform_body_force,
                            IntVect const& blocking_factor,
                            IntVect const& max_grid_size, bool save_mapping,
                            std::vector<SurfelBoxData> const& local_surfels,
                            unsigned surfel_write_threads) {
  WriteCasePackageImpl(directory, geom, macro_field, boundary,
                       uniform_body_force, blocking_factor, max_grid_size,
                       save_mapping, &local_surfels, surfel_write_threads);
}

void WriteRefinedCasePackage(
    std::string const& directory, Geometry const& coarse_geometry,
    BoxArray const& coarse_boxes, DistributionMapping const& coarse_mapping,
    std::vector<RefinedLevelInput> const& refined_levels,
    InitialMacroFill const& fill_macros, BoundaryConditions const& boundary,
    BodyForce const& uniform_body_force, IntVect const& blocking_factor,
    IntVect const& max_grid_size, bool save_mapping,
    RefinedSurfelFill const& fill_surfels, bool sparse_layout,
    RefinedTransportWrite const& write_transport,
    bool write_split_sponge_widths, unsigned surfel_write_threads) {
  bool const has_surfels = static_cast<bool>(fill_surfels);
  bool const has_transport = static_cast<bool>(write_transport);
  bool const asymmetric_sponge =
      boundary.inlet_sponge_width_cells != boundary.outlet_sponge_width_cells;
  bool const split_sponge = write_split_sponge_widths || asymmetric_sponge;
  char const* version =
      has_transport
          ? (split_sponge ? case_version_v14 : case_version_v13)
          : (sparse_layout
                 ? case_version_v12
                 : (has_surfels ? case_version_v11 : case_version_v10));
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !has_transport || (has_surfels && sparse_layout),
      "Reflected transport requires sparse refined Surfels.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !split_sponge || has_transport,
      "Separate inlet and outlet sponge widths require a sparse reflected "
      "transport case package.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !refined_levels.empty() && refined_levels.size() <= 16 && fill_macros,
      "Refined writing requires 1 to 16 refined levels and an initial-field "
      "callback.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      coarse_boxes.isDisjoint() &&
          coarse_boxes.minimalBox() == coarse_geometry.Domain() &&
          coarse_boxes.numPts() == coarse_geometry.Domain().numPts(),
      "Refined base boxes must cover the complete coarse domain.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      uniform_body_force.x == 0.0 && uniform_body_force.y == 0.0 &&
          uniform_body_force.z == 0.0,
      "Fixed refinement requires zero body force.");
  bool const open_x = boundary.lo[0] == BoundaryCondition::VelocityInlet &&
                      boundary.hi[0] == BoundaryCondition::PressureOutlet &&
                      !coarse_geometry.isPeriodic(0);
  bool const periodic_x = boundary.lo[0] == BoundaryCondition::Periodic &&
                          boundary.hi[0] == BoundaryCondition::Periodic &&
                          coarse_geometry.isPeriodic(0);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      has_surfels ? (open_x || periodic_x) : periodic_x,
      "V10 requires periodic x; V11 supports periodic x or the x-low "
      "velocity inlet and x-high pressure outlet pair.");
  if (open_x) {
    ValidateOpenBoundaryParameters(boundary);
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      SpongeWidthsFit(boundary, coarse_geometry.Domain().length(0), open_x),
      "Refined sponge widths are measured in level-0 cells and must fit "
      "within the x-open domain.");
  if (has_surfels && HasSponge(boundary)) {
    Box const& first_patch = refined_levels.front().coarse_region;
    Box const& domain = coarse_geometry.Domain();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        first_patch.smallEnd(0) >=
                domain.smallEnd(0) + boundary.inlet_sponge_width_cells + 1 &&
            first_patch.bigEnd(0) <=
                domain.bigEnd(0) - boundary.outlet_sponge_width_cells - 1,
        "First refined patch must stay one level-0 cell outside both "
        "open-boundary sponge layers.");
  }
  for (int d = 1; d < 3; ++d) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        boundary.lo[d] == BoundaryCondition::Periodic &&
            boundary.hi[d] == BoundaryCondition::Periodic &&
            coarse_geometry.isPeriodic(d),
        "Fixed refinement requires paired periodic y/z boundaries.");
  }
  Box parent_region = coarse_geometry.Domain();
  BoxArray parent_boxes = coarse_boxes;
  for (auto const& child : refined_levels) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        child.coarse_region.ok() && CanRefineByTwo(child.coarse_region) &&
            amrex::grow(parent_region, -2).contains(child.coarse_region),
        "Each refined region must fit integer index and point-count "
        "ranges and stay two cells inside its parent patch.");
    Box const child_region = amrex::refine(child.coarse_region, 2);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !child.boxes.empty() && child.boxes.isDisjoint() &&
            child.boxes.minimalBox() == child_region &&
            (sparse_layout || child.boxes.numPts() == child_region.numPts()),
        "Refined child layout must be disjoint and match its declared bounds.");
    for (int index = 0; index < child.boxes.size(); ++index) {
      Box const parent_box = amrex::coarsen(child.boxes[index], 2);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !sparse_layout ||
              parent_boxes.contains(amrex::grow(parent_box, 2), true),
          "Sparse child box needs two valid parent cells on every side.");
      for (int d = 0; d < 3; ++d) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            child.boxes[index].smallEnd(d) % 2 == 0 &&
                child.boxes[index].bigEnd(d) % 2 != 0,
            "Refined child boxes must align with complete parent-cell "
            "volumes.");
      }
    }
    parent_region = child_region;
    parent_boxes = child.boxes;
  }

  int const ranks = ParallelDescriptor::NProcs();
  std::vector<char> local_signature(signature_bytes, '\0');
  std::vector<char> signatures;
  if (save_mapping) {
    std::string const signature = CurrentRankSignature();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        signature.size() < signature_bytes,
        "Rank hardware signature exceeds package field size.");
    std::copy(signature.begin(), signature.end(), local_signature.begin());
    if (ParallelDescriptor::IOProcessor()) {
      signatures.resize(static_cast<std::size_t>(ranks) * signature_bytes);
    }
    ParallelDescriptor::Gather(local_signature.data(), signature_bytes,
                               signatures.data(), signature_bytes,
                               ParallelDescriptor::IOProcessorNumber());
  }

  if (ParallelDescriptor::IOProcessor()) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::filesystem::create_directories(directory),
        "Case package output directory must not already exist.");
  }
  ParallelDescriptor::Barrier();

  std::array<Real, 3> prob_lo;
  std::array<Real, 3> prob_hi;
  Array<int, 3> periodic{};
  for (int d = 0; d < 3; ++d) {
    prob_lo[d] = coarse_geometry.ProbLo(d);
    prob_hi[d] = coarse_geometry.ProbHi(d);
    periodic[d] = coarse_geometry.isPeriodic(d);
  }
  Box level_domain = coarse_geometry.Domain();
  double phase_seconds[4]{};
  for (int level = 0; level <= static_cast<int>(refined_levels.size());
       ++level) {
    auto const& boxes =
        level == 0 ? coarse_boxes : refined_levels[level - 1].boxes;
    auto const& mapping =
        level == 0 ? coarse_mapping : refined_levels[level - 1].mapping;
    Geometry const level_geometry(level_domain, RealBox(prob_lo, prob_hi), 0,
                                  periodic);
    double const macros_start = amrex::second();
    {
      MultiFab macros(boxes, mapping, 4, 0);
      fill_macros(level, macros, level_geometry);
      ValidateInitialMacros(macros);
      VisMF::Write(macros, directory + "/InitialMacros" +
                               (level == 0 ? "" : "_" + std::to_string(level)));
    }
    phase_seconds[0] += amrex::second() - macros_start;
    if (has_surfels &&
        (sparse_layout || level == static_cast<int>(refined_levels.size()))) {
      double const surfels_start = amrex::second();
      BoxArray covered_by_child;
      BoxArray const* covered = nullptr;
      if (level < static_cast<int>(refined_levels.size())) {
        covered_by_child = amrex::coarsen(refined_levels[level].boxes, 2);
        covered = &covered_by_child;
      }
      auto local_surfels =
          fill_surfels(level, boxes, mapping, level_geometry, covered);
      if (sparse_layout) {
        ValidateLevelFluidBoxes(boxes, covered, local_surfels,
                                level ==
                                    static_cast<int>(refined_levels.size()));
      }
      if (level == static_cast<int>(refined_levels.size())) {
        ValidateFinestSurfelSupport(boxes, local_surfels, sparse_layout);
      }
      phase_seconds[1] += amrex::second() - surfels_start;
      double const surfel_write_start = amrex::second();
      std::string const level_directory =
          RefinedSurfelDirectory(directory, level);
      if (ParallelDescriptor::IOProcessor()) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            std::filesystem::create_directory(level_directory),
            "Could not create refined Surfel level directory.");
      }
      ParallelDescriptor::Barrier();
      WriteSurfelBoxes(level_directory, boxes, mapping, local_surfels,
                       surfel_write_threads);
      phase_seconds[2] += amrex::second() - surfel_write_start;
    }
    if (has_transport && level == static_cast<int>(refined_levels.size())) {
      double const transport_start = amrex::second();
      write_transport(level, directory, level_geometry, boxes, mapping);
      phase_seconds[3] += amrex::second() - transport_start;
    }
    if (level < static_cast<int>(refined_levels.size())) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          CanRefineByTwo(level_domain),
          "Refined level geometry would exceed AMReX index or point-count "
          "range.");
      level_domain.refine(2);
    }
  }

  ParallelDescriptor::Barrier();
  if (ParallelDescriptor::IOProcessor()) {
    std::ofstream header(directory + "/Header");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(header.good(),
                                     "Could not write case package Header.");
    header << std::setprecision(17) << version << '\n';
    header << "dimensionless\n";
    for (int d = 0; d < 3; ++d) {
      header << static_cast<int>(boundary.lo[d]) << ' '
             << static_cast<int>(boundary.hi[d]) << ' ';
    }
    header << '\n'
           << uniform_body_force.x << ' ' << uniform_body_force.y << ' '
           << uniform_body_force.z << '\n';
    header << has_surfels << ' ' << boundary.inlet_velocity[0] << ' '
           << boundary.inlet_velocity[1] << ' ' << boundary.inlet_velocity[2]
           << ' ' << boundary.outlet_density << '\n'
           << boundary.inlet_sponge_width_cells;
    if (version == case_version_v14) {
      header << ' ' << boundary.outlet_sponge_width_cells;
    }
    header << '\n';
    for (int d = 0; d < 3; ++d) {
      header << coarse_geometry.ProbLo(d) << ' ' << coarse_geometry.ProbHi(d)
             << ' ';
    }
    header << '\n';
    for (int d = 0; d < 3; ++d) {
      header << blocking_factor[d] << ' ' << max_grid_size[d] << ' ';
    }
    header << '\n';
    coarse_boxes.writeOn(header);
    header << '\n' << (save_mapping ? ranks : 0) << '\n';
    if (save_mapping) {
      for (int owner : coarse_mapping.ProcessorMap()) {
        header << owner << ' ';
      }
      header << '\n';
      for (int rank = 0; rank < ranks; ++rank) {
        header << std::quoted(std::string(signatures.data() +
                                          static_cast<std::size_t>(rank) *
                                              signature_bytes))
               << '\n';
      }
    }
    header << refined_levels.size() << '\n';
    for (auto const& child : refined_levels) {
      header << 2 << '\n' << child.coarse_region << '\n';
      child.boxes.writeOn(header);
      header << '\n';
      if (save_mapping) {
        for (int owner : child.mapping.ProcessorMap()) {
          header << owner << ' ';
        }
        header << '\n';
      }
    }
    if (has_surfels) {
      header << refined_levels.size() << '\n';
    }
    if (has_transport) {
      header << 1 << '\n';
    }
    header.close();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        header.good(), "Could not finish writing case package Header.");
    WriteCompleteMarker(directory, version);
  }
  ParallelDescriptor::Barrier();
  BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, phase_seconds, 4, MPI_DOUBLE,
                               MPI_MAX, ParallelDescriptor::Communicator()));
  amrex::Print() << "PREPROCESS package rank-max seconds: initial_macros="
                 << phase_seconds[0] << " surfel_geometry=" << phase_seconds[1]
                 << " surfel_write=" << phase_seconds[2]
                 << " transport=" << phase_seconds[3] << '\n';
}

LoadedCasePackage ReadCasePackage(std::string const& directory) {
  std::string marker;
  {
    Vector<char> bytes;
    ParallelDescriptor::ReadAndBcastFile(directory + "/Complete", bytes);
    case_io::MemoryInputBuffer input_buffer(bytes.data(), bytes.size() - 1);
    std::istream input(&input_buffer);
    input >> marker;
    std::string extra;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !(input >> extra), "Case package Complete has extra records.");
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      marker == case_version_v4 || marker == case_version_v6 ||
          marker == case_version_v7 || marker == case_version_v8 ||
          marker == case_version_v10 || marker == case_version_v11 ||
          marker == case_version_v12 || marker == case_version_v13 ||
          marker == case_version_v14,
      "Case package Complete is empty or has an unsupported version: " +
          directory + "/Complete; regenerate the package.");
  Vector<char> buffer;
  ParallelDescriptor::ReadAndBcastFile(directory + "/Header", buffer);
  case_io::MemoryInputBuffer header_buffer(buffer.data(), buffer.size() - 1);
  std::istream input(&header_buffer);
  std::string version;
  input >> version;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      version == marker,
      "Case package Header version is missing or differs from Complete: " +
          directory + "/Header; regenerate the package.");
  LoadedCasePackage package;
  package.version = version;
  package.has_surfels = version == case_version_v6;
  input >> package.units;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      package.units == "dimensionless",
      "Case package requires dimensionless units.");
  for (int d = 0; d < 3; ++d) {
    int lo = 0;
    int hi = 0;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        static_cast<bool>(input >> lo >> hi),
        "Case package Header is missing boundary conditions.");
    int const max_boundary =
        version == case_version_v7 || version == case_version_v8 ||
                version == case_version_v10 || version == case_version_v11 ||
                IsSparseVersion(version)
            ? static_cast<int>(BoundaryCondition::PressureOutlet)
            : static_cast<int>(BoundaryCondition::NoSlipWall);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        lo >= 0 && lo <= max_boundary && hi >= 0 && hi <= max_boundary,
        "Case package has an unsupported boundary type.");
    package.boundary.lo[d] = static_cast<BoundaryCondition>(lo);
    package.boundary.hi[d] = static_cast<BoundaryCondition>(hi);
  }
  input >> package.uniform_body_force.x >> package.uniform_body_force.y >>
      package.uniform_body_force.z;
  if (version == case_version_v7 || version == case_version_v8 ||
      version == case_version_v10 || version == case_version_v11 ||
      IsSparseVersion(version)) {
    input >> package.has_surfels >> package.boundary.inlet_velocity[0] >>
        package.boundary.inlet_velocity[1] >>
        package.boundary.inlet_velocity[2] >> package.boundary.outlet_density;
    if (version == case_version_v8 || version == case_version_v10 ||
        version == case_version_v11 || IsSparseVersion(version)) {
      input >> package.boundary.inlet_sponge_width_cells;
      if (version == case_version_v14) {
        input >> package.boundary.outlet_sponge_width_cells;
      } else {
        package.boundary.outlet_sponge_width_cells =
            package.boundary.inlet_sponge_width_cells;
      }
    }
  }
  for (int d = 0; d < 3; ++d) {
    input >> package.prob_lo[d] >> package.prob_hi[d];
  }
  for (int d = 0; d < 3; ++d) {
    input >> package.blocking_factor[d] >> package.max_grid_size[d];
  }
  package.boxes.readFrom(input);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !package.boxes.empty() && package.boxes.isDisjoint() &&
          package.boxes.numPts() == package.boxes.minimalBox().numPts(),
      "Case package base boxes must cover their complete domain.");
  int saved_ranks = 0;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      static_cast<bool>(input >> saved_ranks) && saved_ranks >= 0,
      "Case package Header has an invalid saved rank count.");
  if (saved_ranks > 0) {
    package.recommended_mapping.resize(package.boxes.size());
    for (int& owner : package.recommended_mapping) {
      input >> owner;
    }
    package.recommended_rank_signatures.resize(saved_ranks);
    for (auto& signature : package.recommended_rank_signatures) {
      input >> std::quoted(signature);
    }
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!input.fail(),
                                   "Case package Header is incomplete.");
  if (package.boundary.lo[0] == BoundaryCondition::VelocityInlet &&
      package.boundary.hi[0] == BoundaryCondition::PressureOutlet) {
    ValidateOpenBoundaryParameters(package.boundary);
  }
  for (int owner : package.recommended_mapping) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        owner >= 0 && owner < saved_ranks,
        "Case package mapping contains an invalid rank.");
  }
  if (version == case_version_v10 || version == case_version_v11 ||
      IsSparseVersion(version)) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        IsSparseVersion(version) ||
            package.has_surfels == (version == case_version_v11),
        "V10 excludes Surfels; V11 requires finest-level Surfels.");
    bool const sparse_layout = IsSparseVersion(version);
    bool const periodic_x =
        package.boundary.lo[0] == BoundaryCondition::Periodic &&
        package.boundary.hi[0] == BoundaryCondition::Periodic;
    bool const open_x =
        package.boundary.lo[0] == BoundaryCondition::VelocityInlet &&
        package.boundary.hi[0] == BoundaryCondition::PressureOutlet;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        (version == case_version_v10 ? periodic_x : periodic_x || open_x) &&
            package.boundary.lo[1] == BoundaryCondition::Periodic &&
            package.boundary.hi[1] == BoundaryCondition::Periodic &&
            package.boundary.lo[2] == BoundaryCondition::Periodic &&
            package.boundary.hi[2] == BoundaryCondition::Periodic &&
            package.uniform_body_force.x == 0.0 &&
            package.uniform_body_force.y == 0.0 &&
            package.uniform_body_force.z == 0.0 &&
            SpongeWidthsFit(package.boundary,
                            package.boxes.minimalBox().length(0), open_x),
        "Refined package requires zero force, periodic y/z, and supported "
        "x boundaries and sponge width.");
    int refined_count = 0;
    input >> refined_count;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !input.fail() && refined_count > 0 && refined_count <= 16,
        "Refined case package requires 1 to 16 refined levels.");
    package.refined_levels.resize(refined_count);
    Box parent_region = package.boxes.minimalBox();
    BoxArray parent_boxes = package.boxes;
    for (auto& child : package.refined_levels) {
      input >> child.ratio;
      input >> child.coarse_region;
      child.boxes.readFrom(input);
      if (saved_ranks > 0) {
        child.recommended_mapping.resize(child.boxes.size());
        for (int& owner : child.recommended_mapping) {
          input >> owner;
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              owner >= 0 && owner < saved_ranks,
              "Refined case mapping contains an invalid rank.");
        }
      }
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !input.fail() && child.ratio == 2 && child.coarse_region.ok() &&
              CanRefineByTwo(child.coarse_region) &&
              amrex::grow(parent_region, -2).contains(child.coarse_region),
          "Refined region exceeds AMReX index or point-count range or "
          "its parent patch.");
      Box const child_region = amrex::refine(child.coarse_region, 2);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !child.boxes.empty() && child.boxes.isDisjoint() &&
              child.boxes.minimalBox() == child_region &&
              (sparse_layout || child.boxes.numPts() == child_region.numPts()),
          "Case package has an invalid nested 2:1 refined region.");
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !sparse_layout || child.coarse_region ==
                                amrex::coarsen(child.boxes, 2).minimalBox(),
          "Sparse child bounds must match its actual boxes.");
      for (int index = 0; index < child.boxes.size(); ++index) {
        Box const& box = child.boxes[index];
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            !sparse_layout || parent_boxes.contains(
                                  amrex::grow(amrex::coarsen(box, 2), 2), true),
            "Sparse child box needs two valid parent cells on every side.");
        for (int d = 0; d < 3; ++d) {
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              box.smallEnd(d) % 2 == 0 && box.bigEnd(d) % 2 != 0,
              "Refined boxes must align with parent-cell boundaries.");
        }
      }
      parent_region = child.boxes.minimalBox();
      parent_boxes = child.boxes;
    }
    if (version == case_version_v11 || (sparse_layout && package.has_surfels)) {
      input >> package.surfel_level;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !input.fail() && package.surfel_level == refined_count,
          "Refined Surfels must reside on the finest level.");
      if (HasSponge(package.boundary)) {
        Box const& first_patch = package.refined_levels.front().coarse_region;
        Box const domain = package.boxes.minimalBox();
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            first_patch.smallEnd(0) >=
                    domain.smallEnd(0) +
                        package.boundary.inlet_sponge_width_cells + 1 &&
                first_patch.bigEnd(0) <=
                    domain.bigEnd(0) -
                        package.boundary.outlet_sponge_width_cells - 1,
            "First refined patch must stay outside both level-0 "
            "open-boundary sponge layers.");
      }
    }
    if (IsReflectedVersion(version)) {
      int reflected_transport = 0;
      input >> reflected_transport;
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !input.fail() && package.has_surfels && reflected_transport == 1,
          "Reflected packages require a complete finest-level transport plan.");
      package.has_reflected_transport = true;
    }
  }

  std::string extra;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!(input >> extra),
                                   "Case package Header has extra records.");

  package.has_fluid_volume_records =
      IsSparseVersion(version) && package.has_surfels;
  return package;
}

int LevelCount(LoadedCasePackage const& package) {
  return 1 + static_cast<int>(package.refined_levels.size());
}

BoxArray const& LevelBoxes(LoadedCasePackage const& package, int level) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      level >= 0 && level < LevelCount(package),
      "Requested case level is outside the package level range.");
  return level == 0 ? package.boxes : package.refined_levels[level - 1].boxes;
}

Geometry LevelGeometry(LoadedCasePackage const& package, int level) {
  LevelBoxes(package, level);
  Box domain = package.boxes.minimalBox();
  for (int child = 0; child < level; ++child) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        CanRefineByTwo(domain),
        "Case level geometry exceeds AMReX index or point-count range.");
    domain.refine(2);
  }
  Array<int, 3> periodic{};
  for (int d = 0; d < 3; ++d) {
    periodic[d] = package.boundary.lo[d] == BoundaryCondition::Periodic;
  }
  RealBox bounds(package.prob_lo, package.prob_hi);
  return {domain, bounds, 0, periodic};
}

Geometry CaseGeometry(LoadedCasePackage const& package) {
  return LevelGeometry(package, 0);
}

DistributionMapping SelectLevelMapping(LoadedCasePackage const& package,
                                       int level, bool report_details) {
  auto const& boxes = LevelBoxes(package, level);
  auto const& recommended =
      level == 0 ? package.recommended_mapping
                 : package.refined_levels[level - 1].recommended_mapping;
  bool const has_recommendation = !recommended.empty();
  bool const rank_count_matches = package.recommended_rank_signatures.size() ==
                                  ParallelDescriptor::NProcs();
  bool use_mapping = has_recommendation && rank_count_matches;
  if (use_mapping) {
    int const rank = ParallelDescriptor::MyProc();
    use_mapping =
        package.recommended_rank_signatures[rank] == CurrentRankSignature();
    ParallelDescriptor::ReduceBoolAnd(use_mapping);
  }
  char const* reason = use_mapping           ? "matched"
                       : !has_recommendation ? "no_recommendation"
                       : !rank_count_matches ? "rank_count_mismatch"
                                             : "hardware_mismatch";
  Print() << "CASE PACKAGE "
          << (level == 0 ? "mapping="
                         : "level" + std::to_string(level) + "_mapping=")
          << (use_mapping ? "recommended" : "remapped") << " reason=" << reason
          << '\n';
  DistributionMapping mapping = use_mapping ? DistributionMapping(recommended)
                                            : DistributionMapping(boxes);
  if (report_details) {
    char const* visible = std::getenv("CUDA_VISIBLE_DEVICES");
#ifdef AMREX_USE_GPU
    int const device_id = Gpu::Device::deviceId();
#else
    int const device_id = -1;
#endif
    std::ostringstream metadata;
    metadata << "device_id=" << device_id
             << " visible_devices=" << (visible == nullptr ? "unset" : visible);
    std::string const local_metadata = metadata.str();
    std::string const local_signature = CurrentRankSignature();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        local_metadata.size() + local_signature.size() + 2 <=
            mapping_report_bytes,
        "Rank mapping report exceeds its metadata field size.");
    // Pack two strings so only the I/O rank needs to print mapping rows.
    std::array<char, mapping_report_bytes> local_bytes{};
    std::copy(local_metadata.begin(), local_metadata.end(),
              local_bytes.begin());
    std::copy(local_signature.begin(), local_signature.end(),
              local_bytes.begin() + local_metadata.size() + 1);
    int const ranks = ParallelDescriptor::NProcs();
    std::vector<char> gathered;
    if (ParallelDescriptor::IOProcessor()) {
      gathered.resize(static_cast<std::size_t>(ranks) * mapping_report_bytes);
    }
    ParallelDescriptor::Gather(local_bytes.data(), mapping_report_bytes,
                               gathered.data(), mapping_report_bytes,
                               ParallelDescriptor::IOProcessorNumber());
    if (ParallelDescriptor::IOProcessor()) {
      std::vector<int> box_counts(ranks);
      std::vector<Long> cell_counts(ranks);
      std::vector<std::string> box_ids(ranks);
      auto const& owners = mapping.ProcessorMap();
      for (int box = 0; box < boxes.size(); ++box) {
        int const rank = owners[box];
        if (box_counts[rank]++ != 0) {
          box_ids[rank] += ',';
        }
        box_ids[rank] += std::to_string(box);
        cell_counts[rank] += boxes[box].numPts();
      }
      std::string const level_label =
          level == 0 ? "" : "level=" + std::to_string(level) + " ";
      for (int rank = 0; rank < ranks; ++rank) {
        char const* metadata =
            gathered.data() +
            static_cast<std::size_t>(rank) * mapping_report_bytes;
        std::string const rank_metadata(metadata);
        std::string const rank_signature(metadata + rank_metadata.size() + 1);
        Print() << "CASE_MAPPING " << level_label << "rank=" << rank << ' '
                << rank_metadata << " boxes=" << box_counts[rank]
                << " cells=" << cell_counts[rank]
                << " box_ids=" << box_ids[rank]
                << " hardware=" << rank_signature << '\n';
      }
    }
  }
  return mapping;
}

DistributionMapping SelectCaseMapping(LoadedCasePackage const& package,
                                      bool report_details) {
  return SelectLevelMapping(package, 0, report_details);
}

void ReadLevelInitialMacros(std::string const& directory, int level,
                            MultiFab& macro_field) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(level >= 0,
                                   "Case level index must be nonnegative.");
  VisMF::Read(macro_field, directory + "/InitialMacros" +
                               (level == 0 ? "" : "_" + std::to_string(level)));
}

std::vector<SurfelFluidCellData>
ReadRefinedSurfelFluidCells(std::string const& directory, int level,
                            int box_id) {
  return ReadSurfelFluidCells(RefinedSurfelDirectory(directory, level), box_id);
}

std::vector<SurfelBoxData>
ReadRefinedSurfelBoxes(std::string const& directory,
                       LoadedCasePackage const& package,
                       DistributionMapping const& finest_mapping) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      (package.version == case_version_v11 ||
       IsSparseVersion(package.version)) &&
          package.has_surfels &&
          package.surfel_level == LevelCount(package) - 1,
      "Refined Surfel read requires a finest-level Surfel case package.");
  auto const& boxes = LevelBoxes(package, package.surfel_level);
  auto local_surfels =
      ReadSurfelBoxes(RefinedSurfelDirectory(directory, package.surfel_level),
                      boxes, finest_mapping);
  if (IsSparseVersion(package.version)) {
    ValidateLevelFluidBoxes(boxes, nullptr, local_surfels, true);
  }
  ValidateFinestSurfelSupport(boxes, local_surfels,
                              IsSparseVersion(package.version));
  return local_surfels;
}

std::vector<SurfelBoxData>
ReadRefinedFluidBoxes(std::string const& directory,
                      LoadedCasePackage const& package, int level,
                      DistributionMapping const& mapping) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      IsSparseVersion(package.version) && package.has_surfels && level >= 0 &&
          level < LevelCount(package),
      "Multilevel fluid-volume records require a sparse Surfel package.");
  auto const& boxes = LevelBoxes(package, level);
  auto local_boxes =
      ReadSurfelBoxes(RefinedSurfelDirectory(directory, level), boxes, mapping);
  BoxArray covered_by_child;
  BoxArray const* covered = nullptr;
  if (level + 1 < LevelCount(package)) {
    covered_by_child = amrex::coarsen(LevelBoxes(package, level + 1), 2);
    covered = &covered_by_child;
  }
  ValidateLevelFluidBoxes(boxes, covered, local_boxes,
                          level + 1 == LevelCount(package));
  if (level + 1 == LevelCount(package)) {
    ValidateFinestSurfelSupport(boxes, local_boxes, true);
  }
  return local_boxes;
}

std::vector<case_io::ReflectedTransportBoxData>
ReadRefinedTransportBoxes(std::string const& directory,
                          LoadedCasePackage const& package,
                          DistributionMapping const& finest_mapping) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      IsReflectedVersion(package.version) && package.has_reflected_transport &&
          package.has_surfels &&
          package.surfel_level == LevelCount(package) - 1,
      "Reflected transport read requires a finest-level case package.");
  int const level = package.surfel_level;
  auto const& boxes = LevelBoxes(package, level);
  auto const geometry = LevelGeometry(package, level);
  int const rank = ParallelDescriptor::MyProc();
  std::vector<case_io::ReflectedTransportBoxData> local_boxes;
  for (int box_id = 0; box_id < boxes.size(); ++box_id) {
    if (finest_mapping[box_id] != rank) {
      continue;
    }
    auto box = case_io::ReadReflectedTransportBox(directory, level, box_id);
    for (int d = 0; d < 3; ++d) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          box.box_lower[d] == boxes[box_id].smallEnd(d) &&
              box.box_upper[d] == boxes[box_id].bigEnd(d) &&
              box.cell_size[d] == geometry.CellSize(d),
          "Reflected transport box geometry differs from case Header.");
    }
    local_boxes.push_back(std::move(box));
  }
  return local_boxes;
}

void ReadInitialMacros(std::string const& directory, MultiFab& macro_field) {
  ReadLevelInitialMacros(directory, 0, macro_field);
}

} // namespace lbm3d
