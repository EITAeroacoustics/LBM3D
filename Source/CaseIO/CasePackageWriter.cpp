#include "BlockArchive.H"
#include <AMReX_BLProfiler.H>
#include "CasePackageWriter.H"
#include "GeneratedPackage.H"
#include "OwnedRecordIndex.H"
#include "CasePackagePrivate.H"
#include "PackageManifest.H"
#include "SurfelBoxWriter.H"
#include "SpongePackageWriter.H"

#include <BoundaryGridValidation.H>
#include <FixedLevelGeometry.H>
#include <AMReX_AmrMesh.H>
#include <AMReX_Math.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

using namespace amrex;

namespace lbm3d {

using namespace case_io::detail;

namespace {

// One wire format for all supported combinations. The three flags precede
// the variable-length state, EB2 and sponge records.
void WriteHeaderPrefix(std::ostream& header, BoundaryConditions const& boundary,
                       BodyForce const& force, bool refined,
                       int eb_subdivisions, SpongeDefinition const& sponge,
                       std::vector<BodyRegion> const& bodies = {}) {
  bool const eb = eb_subdivisions != 0;
  header << std::setprecision(17) << case_version_v24 << "\ndimensionless\n";
  for (int d = 0; d < 3; ++d)
    header << static_cast<int>(boundary.lo[d]) << ' '
           << static_cast<int>(boundary.hi[d]) << ' ';
  header << '\n'
         << force.x << ' ' << force.y << ' ' << force.z << '\n'
         << boundary.per_face << ' ' << refined << ' ' << eb << '\n';
  for (int face = 0; face < (boundary.per_face ? 6 : 1); ++face) {
    auto const state = boundary.State(face);
    header << state.density << ' ' << state.velocity[0] << ' '
           << state.velocity[1] << ' ' << state.velocity[2] << '\n';
  }
  if (!bodies.empty()) {
    header << "AMReX_EB2 D3Q19_SUBSTEP_BODIES_V1 " << eb_subdivisions
           << " 1e-12 0\n"
           << bodies.size() << '\n';
    for (auto const& body : bodies)
      header << body.name << ' ' << body.support << '\n';
  } else if (eb)
    header << "AMReX_EB2 D3Q19_SUBSTEP_V1 " << eb_subdivisions << " 1e-12 0\n";
  header << sponge.regions.size() << '\n';
  for (auto const& region : sponge.regions)
    header << region.cells << ' ' << region.normal_axis << ' '
           << region.upper_side << ' ' << region.maximum_strength << '\n';
}

void WriteCompleteMarker(std::string const& directory, int levels, bool eb,
                         bool sponge, case_io::Driver expected) {
  auto const data = PackageManifest(directory, levels, eb, sponge, false);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(data.driver == expected,
                                   "Unexpected case package storage driver.");
  std::ofstream manifest(directory + "/Manifest", std::ios::binary);
  manifest << data.contents;
  manifest.close();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(manifest.good(),
                                   "Could not publish case Manifest.");
  std::string const temporary = directory + "/Complete.tmp";
  std::ofstream complete(temporary);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(complete.good(),
                                   "Could not write case package Complete.");
  complete << case_version_v24 << '\n';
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

void WriteCasePackage(std::string const& directory, Geometry const& geom,
                      MultiFab const& macro_field,
                      BoundaryConditions const& boundary,
                      BodyForce const& uniform_body_force,
                      IntVect const& blocking_factor,
                      IntVect const& max_grid_size,
                      SpongeDefinition const& sponge) {
  BL_PROFILE("LBM.WriteCasePackage");
  bool const sparse_sponge = !sponge.regions.empty();
  bool const open_x = boundary.lo[0] == BoundaryCondition::VelocityInlet &&
                      boundary.hi[0] == BoundaryCondition::DensityOutlet;
  bool const has_open_boundary = HasOpenBoundary(boundary);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      BoundaryConfigurationValid(boundary),
      "Single-level boundary axes must pair periodic, no-slip, symmetry or "
      "y/z far-field faces; x may pair a velocity inlet with a density "
      "outlet, whose side faces cannot be no-slip.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      BoundaryDomainValid(boundary, geom.Domain()),
      "The x inlet/outlet axis needs at least three cells; each y/z "
      "far-field axis needs at least two distinct boundary cells.");
  for (int d = 0; d < 3; ++d) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        (boundary.lo[d] == BoundaryCondition::Periodic) == geom.isPeriodic(d),
        "Single-level periodic boundary must match geometry.is_periodic.");
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      BodyForceFinite(uniform_body_force) &&
          (!has_open_boundary || BodyForceZero(uniform_body_force)),
      "Single-level body force must be finite; open boundaries require "
      "zero force.");
  if (has_open_boundary || boundary.per_face) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        OpenBoundaryValuesValid(boundary),
        "Open-boundary reference velocity and density must be finite, "
        "with |u|<0.3 and rho>0.");
  }
  if (sparse_sponge) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !boundary.per_face && open_x &&
            SpongeDefinitionValid(sponge, geom.Domain()) &&
            SpongeFacesMatchBoundary(sponge, boundary),
        "Sponge regions require x inlet/outlet, valid level-0 boxes and "
        "strengths, and open or compatible mirror faces.");
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      macro_field.nComp() == 4 && macro_field.nGrowVect() == IntVect(0),
      "Case package requires four valid-only macro fields.");
  auto const& base_boxes = macro_field.boxArray();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !base_boxes.empty() && base_boxes.isDisjoint() &&
          base_boxes.minimalBox() == geom.Domain() &&
          base_boxes.numPts() == geom.Domain().numPts(),
      "Single-level case boxes must cover the complete geometry domain.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      BoundaryLayoutValid(boundary, geom.Domain(), base_boxes),
      "An x inlet/outlet face needs at least two cells along x in every "
      "touching grid box; increase blocking_factor or max_grid_size.");
  ValidateInitialMacros(macro_field);
  SpongeLayout const sponge_layout =
      sparse_sponge ? BuildSpongeLayout(base_boxes, sponge) : SpongeLayout{};
  auto const output_driver = case_io::OutputDriver();
  case_io::ValidateDriver(output_driver);
  if (ParallelDescriptor::IOProcessor()) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::filesystem::create_directories(directory),
        "Case package output directory must not already exist.");
  }
  ParallelDescriptor::Barrier();
  case_io::WriteField(directory + "/InitialMacros", macro_field);
  if (sparse_sponge) {
    WriteSpongeStrength(directory, sponge_layout, macro_field.DistributionMap(),
                        sponge);
  }
  ParallelDescriptor::Barrier();
  if (ParallelDescriptor::IOProcessor()) {
    std::ofstream header(directory + "/Header");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(header.good(),
                                     "Could not write case package Header.");
    WriteHeaderPrefix(header, boundary, uniform_body_force, false, 0, sponge);
    for (int d = 0; d < 3; ++d) {
      header << geom.ProbLo(d) << ' ' << geom.ProbHi(d) << ' ';
    }
    header << '\n';
    for (int d = 0; d < 3; ++d) {
      header << blocking_factor[d] << ' ' << max_grid_size[d] << ' ';
    }
    header << '\n';
    macro_field.boxArray().writeOn(header);
    // Reserved mapping slot: packages no longer bind boxes to ranks.
    header << '\n' << 0 << '\n';
    header.close();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        header.good(), "Could not finish writing case package Header.");
    WriteCompleteMarker(directory, 1, false, sparse_sponge, output_driver);
  }
  ParallelDescriptor::Barrier();
}

void ValidateRefinedGrid(amrex::Geometry const& coarse_geometry,
                         amrex::BoxArray const& coarse_boxes,
                         std::vector<RefinedLevelInput> const& refined_levels,
                         BoundaryConditions const& boundary,
                         BodyForce const& uniform_body_force,
                         bool sparse_layout, SpongeDefinition const& sponge) {
  AMREX_ALWAYS_ASSERT(!refined_levels.empty() && refined_levels.size() <= 16);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !boundary.per_face, "Per-face states require a single-level package.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      coarse_boxes.isDisjoint() &&
          coarse_boxes.minimalBox() == coarse_geometry.Domain() &&
          coarse_boxes.numPts() == coarse_geometry.Domain().numPts(),
      "Refined base boxes must cover the complete coarse domain.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      BoundaryLayoutValid(boundary, coarse_geometry.Domain(), coarse_boxes),
      "An x inlet/outlet face needs at least two cells along x in every "
      "touching base grid box; increase blocking_factor or max_grid_size.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      BoundaryDomainValid(boundary, coarse_geometry.Domain()),
      "The x inlet/outlet axis needs at least three cells; each y/z "
      "far-field axis needs at least two distinct boundary cells.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      BodyForceZero(uniform_body_force),
      "Fixed refinement requires zero body force.");
  bool const open_x = boundary.lo[0] == BoundaryCondition::VelocityInlet &&
                      boundary.hi[0] == BoundaryCondition::DensityOutlet &&
                      !coarse_geometry.isPeriodic(0);
  bool const periodic_x = boundary.lo[0] == BoundaryCondition::Periodic &&
                          boundary.hi[0] == BoundaryCondition::Periodic &&
                          coarse_geometry.isPeriodic(0);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      sparse_layout ? (open_x || periodic_x) : periodic_x,
      "Dense refinement requires periodic x; Surfel packages support periodic "
      "x or the "
      "x-low "
      "velocity inlet and x-high density outlet pair.");
  if (HasOpenBoundary(boundary)) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        OpenBoundaryValuesValid(boundary),
        "Open-boundary reference velocity and density must be finite, "
        "with |u|<0.3 and rho>0.");
  }
  if (!sponge.regions.empty()) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        open_x && SpongeDefinitionValid(sponge, coarse_geometry.Domain()) &&
            SpongeFacesMatchBoundary(sponge, boundary),
        "Sponge regions require x inlet/outlet, valid level-0 boxes and "
        "strengths, and open or compatible mirror faces.");
    for (SpongeRegion const& region : sponge.regions) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !(amrex::grow(region.cells, 1) & refined_levels.front().coarse_region)
               .ok(),
          "Level-0 sparse sponge must stay one cell outside the first "
          "refined patch.");
    }
  }
  for (int d = 1; d < 3; ++d) {
    bool const periodic = boundary.lo[d] == BoundaryCondition::Periodic &&
                          boundary.hi[d] == BoundaryCondition::Periodic &&
                          coarse_geometry.isPeriodic(d);
    bool const far_field = boundary.lo[d] == BoundaryCondition::FarField &&
                           boundary.hi[d] == BoundaryCondition::FarField &&
                           !coarse_geometry.isPeriodic(d);
    bool const symmetry = boundary.lo[d] == BoundaryCondition::Symmetry &&
                          boundary.hi[d] == BoundaryCondition::Symmetry &&
                          !coarse_geometry.isPeriodic(d);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        periodic || (sparse_layout && (far_field || symmetry)),
        "Fixed refinement requires paired periodic y/z faces, or paired "
        "far-field or symmetry faces with Surfels.");
  }
  Box parent_region = coarse_geometry.Domain();
  BoxArray parent_boxes = coarse_boxes;
  for (auto const& child : refined_levels) {
    ValidateRefinedChildGeometry(child.coarse_region, child.boxes,
                                 parent_region, parent_boxes, sparse_layout);
    parent_region = child.boxes.minimalBox();
    parent_boxes = child.boxes;
  }
}

namespace {
// V24 records one parent bound per child. Project just the current mesh
// into the SDK's level descriptors. These handles never survive a call.
std::vector<RefinedLevelInput> PackageLevels(AmrMesh const& mesh) {
  int const finest = mesh.finestLevel();
  AMREX_ALWAYS_ASSERT(finest >= 1 && finest <= 16);
  std::vector<RefinedLevelInput> levels;
  levels.reserve(finest);
  for (int level = 1; level <= finest; ++level) {
    auto const& parent = mesh.Geom(level - 1).Domain();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        grid::CanRefineByTwo(parent) &&
            amrex::refine(parent, 2) == mesh.Geom(level).Domain(),
        "Fixed level geometry requires a representable 2:1 domain.");
    auto const& boxes = mesh.boxArray(level);
    levels.push_back({amrex::coarsen(boxes, 2).minimalBox(), boxes,
                      mesh.DistributionMap(level)});
  }
  return levels;
}

void WriteLevel(std::string const& directory, BoxArray const& boxes,
                DistributionMapping const& mapping,
                std::vector<SurfelBoxData> const& records, unsigned threads) {
  WriteSurfelBoxes(directory, boxes, mapping, records, threads);
}

void WriteLevel(std::string const& directory, BoxArray const& boxes,
                DistributionMapping const& mapping,
                case_io::SurfelLayout const& records, unsigned threads) {
  AMREX_ALWAYS_ASSERT(records.boxArray() == boxes &&
                      records.DistributionMap() == mapping);
  case_io::WriteGeneratedSurfels(directory, records, threads);
}

template <class GeometryAt, class Fill>
void WriteLevels(std::string const& directory, Geometry const& coarse_geometry,
                 BoxArray const& coarse_boxes,
                 DistributionMapping const& coarse_mapping,
                 std::vector<RefinedLevelInput> const& refined_levels,
                 GeometryAt const& geometry_at,
                 InitialMacroFill const& fill_macros,
                 BoundaryConditions const& boundary,
                 BodyForce const& uniform_body_force,
                 IntVect const& blocking_factor, IntVect const& max_grid_size,
                 Fill const& fill_surfels, bool sparse_layout,
                 RefinedTransportWrite const& write_transport,
                 unsigned surfel_write_threads, SpongeDefinition const& sponge,
                 int eb_subdivisions, std::vector<BodyRegion> const& bodies) {
  ValidateBodyRegions(bodies);
  if (!bodies.empty() && !eb_subdivisions)
    throw std::invalid_argument("Named bodies require EB2");
  BL_PROFILE("LBM.WriteRefinedCasePackage");
  bool const sparse_sponge = !sponge.regions.empty();
  bool const has_surfels = static_cast<bool>(fill_surfels);
  bool const has_transport = static_cast<bool>(write_transport);
  if (has_surfels || eb_subdivisions) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(has_surfels && (eb_subdivisions == 2 ||
                                                     eb_subdivisions == 4 ||
                                                     eb_subdivisions == 8),
                                     "Invalid EB2 package settings.");
  }

  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      has_surfels ? (has_transport && sparse_layout)
                  : (!has_transport && !sparse_layout),
      "Refined Surfels require a sparse reflected transport plan; "
      "Dense refinement uses a complete patch without Surfels.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !refined_levels.empty() && refined_levels.size() <= 16 && fill_macros,
      "Refined writing requires 1 to 16 refined levels and an initial-field "
      "callback.");
  ValidateRefinedGrid(coarse_geometry, coarse_boxes, refined_levels, boundary,
                      uniform_body_force, sparse_layout, sponge);

  auto const output_driver = case_io::OutputDriver();
  case_io::ValidateDriver(output_driver);
  if (ParallelDescriptor::IOProcessor()) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::filesystem::create_directories(directory),
        "Case package output directory must not already exist.");
  }
  ParallelDescriptor::Barrier();

  SpongeLayout const sponge_layout =
      sparse_sponge ? BuildSpongeLayout(coarse_boxes, sponge) : SpongeLayout{};
  if (sparse_sponge) {
    WriteSpongeStrength(directory, sponge_layout, coarse_mapping, sponge);
  }

  double phase_seconds[4]{};
  for (int level = 0; level <= static_cast<int>(refined_levels.size());
       ++level) {
    auto const& boxes =
        level == 0 ? coarse_boxes : refined_levels[level - 1].boxes;
    auto const& mapping =
        level == 0 ? coarse_mapping : refined_levels[level - 1].mapping;
    auto const& level_geometry = geometry_at(level);
    double const macros_start = amrex::second();
    {
      MultiFab macros(boxes, mapping, 4, 0);
      fill_macros(level, macros, level_geometry);
      ValidateInitialMacros(macros);
      case_io::WriteField(directory + "/InitialMacros" +
                              (level == 0 ? "" : "_" + std::to_string(level)),
                          macros);
    }
    phase_seconds[0] += amrex::second() - macros_start;
    if (has_surfels) {
      double const surfels_start = amrex::second();
      BoxArray covered_by_child;
      BoxArray const* covered = nullptr;
      if (level < static_cast<int>(refined_levels.size())) {
        covered_by_child = amrex::coarsen(refined_levels[level].boxes, 2);
        covered = &covered_by_child;
      }
      auto local_surfels =
          fill_surfels(level, boxes, mapping, level_geometry, covered);
      ValidateLevelFluidBoxes(boxes, covered,
                              case_io::LocalRecords(local_surfels));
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
      WriteLevel(level_directory, boxes, mapping, local_surfels,
                 surfel_write_threads);
      phase_seconds[2] += amrex::second() - surfel_write_start;
    }
    if (has_transport && level == static_cast<int>(refined_levels.size())) {
      double const transport_start = amrex::second();
      write_transport(level, directory, level_geometry, boxes, mapping);
      phase_seconds[3] += amrex::second() - transport_start;
    }
  }

  ParallelDescriptor::Barrier();
  if (ParallelDescriptor::IOProcessor()) {
    std::ofstream header(directory + "/Header");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(header.good(),
                                     "Could not write case package Header.");
    WriteHeaderPrefix(header, boundary, uniform_body_force, true,
                      eb_subdivisions, sponge, bodies);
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
    // Reserved mapping slot: packages no longer bind boxes to ranks.
    header << '\n' << 0 << '\n';
    header << refined_levels.size() << '\n';
    for (auto const& child : refined_levels) {
      header << 2 << '\n' << child.coarse_region << '\n';
      child.boxes.writeOn(header);
      header << '\n';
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
    WriteCompleteMarker(directory, 1 + static_cast<int>(refined_levels.size()),
                        has_surfels, sparse_sponge, output_driver);
  }
  ParallelDescriptor::Barrier();
  ParallelDescriptor::ReduceRealMax(phase_seconds, 4);
  amrex::Print() << "PREPROCESS package rank-max seconds: initial_macros="
                 << phase_seconds[0] << " surfel_geometry=" << phase_seconds[1]
                 << " surfel_write=" << phase_seconds[2]
                 << " transport=" << phase_seconds[3] << '\n';
}

} // namespace

void WriteRefinedCasePackage(
    std::string const& directory, Geometry const& coarse_geometry,
    BoxArray const& coarse_boxes, DistributionMapping const& coarse_mapping,
    std::vector<RefinedLevelInput> const& refined_levels,
    InitialMacroFill const& fill_macros, BoundaryConditions const& boundary,
    BodyForce const& uniform_body_force, IntVect const& blocking_factor,
    IntVect const& max_grid_size, RefinedSurfelFill const& fill_surfels,
    bool sparse_layout, RefinedTransportWrite const& write_transport,
    unsigned surfel_write_threads, SpongeDefinition const& sponge,
    int eb_subdivisions, std::vector<BodyRegion> const& bodies) {
  auto geometry_at = [&](int level) {
    return grid::MakeFixedLevelGeometry(coarse_geometry, level);
  };
  WriteLevels(directory, coarse_geometry, coarse_boxes, coarse_mapping,
              refined_levels, geometry_at, fill_macros, boundary,
              uniform_body_force, blocking_factor, max_grid_size, fill_surfels,
              sparse_layout, write_transport, surfel_write_threads, sponge,
              eb_subdivisions, bodies);
}

void case_io::ValidateGeneratedGrid(AmrMesh const& mesh,
                                    BoundaryConditions const& boundary,
                                    BodyForce const& uniform_body_force,
                                    bool sparse_layout,
                                    SpongeDefinition const& sponge) {
  ValidateRefinedGrid(mesh.Geom(0), mesh.boxArray(0), PackageLevels(mesh),
                      boundary, uniform_body_force, sparse_layout, sponge);
}

void case_io::WriteGeneratedCasePackage(
    std::string const& directory, AmrMesh const& mesh,
    InitialMacroFill const& fill_macros, BoundaryConditions const& boundary,
    BodyForce const& uniform_body_force, case_io::FillLevel const& fill_surfels,
    bool sparse_layout, RefinedTransportWrite const& write_transport,
    unsigned surfel_write_threads, SpongeDefinition const& sponge,
    int eb_subdivisions, std::vector<BodyRegion> const& bodies) {
  auto geometry_at = [&](int level) -> Geometry const& {
    return mesh.Geom(level);
  };
  WriteLevels(directory, mesh.Geom(0), mesh.boxArray(0),
              mesh.DistributionMap(0), PackageLevels(mesh), geometry_at,
              fill_macros, boundary, uniform_body_force, mesh.blockingFactor(0),
              mesh.effectiveMaxGridSize(0), fill_surfels, sparse_layout,
              write_transport, surfel_write_threads, sponge, eb_subdivisions,
              bodies);
}

} // namespace lbm3d
