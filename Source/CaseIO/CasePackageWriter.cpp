#include "CasePackageWriter.H"

#include "CasePackagePrivate.H"
#include "SurfelBoxWriter.H"

#include <AMReX_Math.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <AMReX_VisMF.H>

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <vector>

using namespace amrex;

namespace lbm3d {

using namespace case_io::detail;

namespace {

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
    ValidateRefinedChildGeometry(child.coarse_region, child.boxes,
                                 parent_region, parent_boxes, sparse_layout);
    parent_region = child.boxes.minimalBox();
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
          case_io::detail::CanRefineByTwo(level_domain),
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

} // namespace lbm3d
