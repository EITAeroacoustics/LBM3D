#include "GeneratedPackage.H"
#include "PreprocessGrid.H"
#include "PreprocessCapacity.H"
#include "PreprocessCase.H"

#include <ArchiveDriver.H>
#include <FilePlan.H>
#include <InitialMacroWriter.H>
#include <InputSession.H>
#include <ResourceLog.H>
#include <BoundaryGridValidation.H>
#include <ParallelGeometry.H>
#include "EbGeometry.H"
#include "EbSurface.H"
#include "EbSubdivisions.H"
#include "EbSamplePlan.H"
#include "SolidCoarsening.H"
#include <SurfaceSupport.H>
#include <SurfaceSupportArchive.H>
#include <SpongeData.H>
#include "CaseRegistry.H"

#include <AMReX.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <mpi.h>

#if defined(__GLIBC__) && !defined(LBM_PREPROCESS_DISABLE_MALLOC_TRIM)
#include <malloc.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

// Check before either output is published. create_directories needs every
// missing ancestor, including one reached through a directory alias.
void CheckPackageDestination(std::string const& directory,
                             std::string const& layout) {
  namespace fs = std::filesystem;
  lbm3d::input::FilePlan files;
  if (!layout.empty()) {
    files.Output("refinement.layout_output", layout, "layout file");
    files.Output("refinement.layout_output", layout + ".partial",
                 "temporary layout file");
  }
  auto const outputs = files.Resolve(directory);
  for (auto parent = fs::absolute(directory).parent_path();;
       parent = parent.parent_path()) {
    if (fs::exists(fs::symlink_status(parent))) {
      if (!fs::is_directory(parent))
        throw std::runtime_error("package.directory: expected a directory at " +
                                 parent.string());
      break;
    }
    if (!outputs.empty()) {
      auto const resolved = fs::weakly_canonical(parent);
      for (auto const& output : outputs)
        if (output.resolved == resolved)
          throw std::runtime_error(output.key + ": " + output.path +
                                   " is needed as a directory by "
                                   "package.directory " +
                                   directory);
    }
  }
}

void FillInitialMacros(amrex::MultiFab& macros, amrex::Geometry const& geometry,
                       lbm3d::PreprocessCase const& preprocess_case) {
  lbm3d::InitialMacroWriter writer(macros, geometry);
  preprocess_case.initial_condition(writer);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      writer.IsFilled(),
      "Case must fill every initial macro field exactly once.");
}

// Public inputs and direct AMReX fixtures meet here. Keep the effective
// settings together and resolve domain-dependent sponge regions only once
// the base mesh is known.
struct PreprocessConfig {
  explicit PreprocessConfig(std::string& directory);
  lbm3d::SpongeDefinition ReadSponge(amrex::Box const& domain) const;

  lbm3d::PreprocessCase definition;
  unsigned workers = lbm3d::preprocess::GeometryWorkerCount();
  int write_threads = static_cast<int>(std::min(4u, workers));
  std::vector<lbm3d::preprocess::EbSurfaceInput> surfaces;
  int subdivisions = lbm3d::preprocess::eb_default_subdivisions;
  int levels = 1;
  std::string layout;
  bool coarsen = false;
  std::string layout_output;

private:
  void ReadRefinement(bool has_stl_surface);
};

lbm3d::PreprocessCase ReadCase() {
  amrex::ParmParse pp("case");
  std::string kind;
  pp.get("kind", kind);
  auto preprocess_case = lbm3d::preprocess::FindNativeCase(kind).make();
  amrex::Vector<amrex::Real> open_velocity;
  if (pp.queryarr("open_velocity", open_velocity)) {
    auto& boundary = preprocess_case.boundary;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !boundary.per_face && lbm3d::HasOpenBoundary(boundary) &&
            open_velocity.size() == 3,
        "case.open_velocity requires open boundaries and three "
        "components.");
    std::copy(open_velocity.begin(), open_velocity.end(),
              boundary.reference_velocity.begin());
  }
  auto const& boundary = preprocess_case.boundary;
  if (int const face = lbm3d::InvalidInletFace(boundary); face >= 0) {
    auto const name =
        std::string(1, "xyz"[face / 2]) + (face % 2 ? "_max" : "_min");
    throw std::invalid_argument("boundary." + name +
                                ".velocity must point inward or be exactly 0 0 "
                                "0. Check initial.velocity when inherited.");
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !lbm3d::HasOpenBoundary(boundary) ||
          lbm3d::OpenBoundaryValuesValid(boundary),
      "Open boundaries require finite |velocity| < 0.3 and positive density.");
  return preprocess_case;
}

PreprocessConfig::PreprocessConfig(std::string& directory) {
  amrex::ParmParse package_pp("package");
  package_pp.get("path", directory);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !package_pp.contains("nfiles") && !package_pp.contains("vismf_noutfiles"),
      "Remove package.nfiles and package.vismf_noutfiles for parallel HDF5.");
  package_pp.query("surfel_write_threads", write_threads);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      write_threads >= 1 && write_threads <= static_cast<int>(workers),
      "package.surfel_write_threads must be 1..available host threads "
      "per rank.");

  definition = ReadCase();
  amrex::ParmParse surface_pp("surface");
  std::string stl_file;
  amrex::Vector<std::string> names;
  surface_pp.queryarr("body_names", names);
  bool const has_stl_surface =
      !names.empty() || surface_pp.query("stl_file", stl_file);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!definition.requires_stl_surface ||
                                       has_stl_surface,
                                   "This case requires surface.stl_file.");
  for (auto key : {"eb_wall_guard", "eb_wall_sampling"}) {
    int enabled = 0;
    surface_pp.query(key, enabled);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        enabled == 0, "curved WMLES is excluded from the LES baseline");
  }
  if (has_stl_surface) {
    surface_pp.query("eb_subdivisions", subdivisions);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        lbm3d::preprocess::ValidEbSubdivisions(subdivisions),
        "surface.eb_subdivisions must be 2, 4 or 8.");
    amrex::ParmParse surfel_pp("surfel");
    for (auto name : {"clipping_fraction", "area_fraction", "grazing_fraction",
                      "fluid_zero_fraction", "target_partition_fraction",
                      "binary_convexity_roundoff_factor"}) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!surfel_pp.contains(name),
                                       "Remove obsolete surfel." +
                                           std::string(name) + " for EB2.");
    }
    amrex::ParmParse eb("eb2");
    double threshold = 1.e-12;
    bool cover = false;
    eb.query("small_volfrac", threshold);
    eb.query("cover_multiple_cuts", cover);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        threshold == 1.e-12 && !cover,
        "EB2 requires small_volfrac=1e-12 and cover_multiple_cuts=false.");
  }

  ReadRefinement(has_stl_surface);
  if (names.empty()) {
    if (has_stl_surface)
      surfaces.push_back({std::move(stl_file), std::nullopt});
  } else {
    surfaces.reserve(names.size());
    for (auto const& name : names) {
      amrex::ParmParse body("body." + name);
      std::string path;
      body.get("stl_file", path);
      amrex::Vector<double> shift;
      body.getarr("translation", shift, 0, 3);
      surfaces.push_back(
          {std::move(path), name, {shift[0], shift[1], shift[2]}});
    }
  }
}

void PreprocessConfig::ReadRefinement(bool has_stl_surface) {
  amrex::ParmParse refinement_pp("refinement");
  bool const explicit_levels = refinement_pp.query("n_levels", levels);
  bool const has_layout = refinement_pp.query("layout_file", layout);
  std::string mode = has_layout ? "layout" : "regions";
  refinement_pp.query("mode", mode);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      has_layout ? mode == "layout" && !layout.empty() && has_stl_surface
                 : mode == "regions",
      "Expected regions or a nonempty layout_file with a fixed STL.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      levels >= 1 && levels <= 17,
      "refinement.n_levels must be between 1 and 17.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !has_stl_surface || (has_layout && !explicit_levels) || levels > 1,
      "STL Surfels require a sparse refined layout and V24 EB2 reflected "
      "transport.");
  if (has_layout && !explicit_levels)
    levels = 0; // Read the count from the layout header.
  refinement_pp.query("coarsen_solid_interior", coarsen);
  refinement_pp.query("layout_output", layout_output);
}

lbm3d::SpongeDefinition
PreprocessConfig::ReadSponge(amrex::Box const& domain) const {
  auto const& boundary = definition.boundary;
  lbm3d::SpongeDefinition sponge;
  for (int axis = 0; axis < 3; ++axis) {
    int const length = domain.length(axis);
    // Two valid widths can overflow int when summed. Subtract each instead.
    int remaining = length;
    for (int side = 0; side < 2; ++side) {
      std::string const face =
          std::string(1, "xyz"[axis]) + (side == 0 ? "_min" : "_max");
      amrex::ParmParse face_pp("sponge." + face);
      int thickness = 0;
      amrex::Real maximum_strength = 0.15;
      face_pp.query("thickness_cells", thickness);
      face_pp.query("maximum_strength", maximum_strength);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          thickness >= 0 && thickness < length,
          "sponge." + face +
              ".thickness_cells must be nonnegative and "
              "smaller than the level-0 domain length.");
      remaining -= thickness;
      if (thickness == 0) {
        continue;
      }
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          lbm3d::SpongeFaceAllowed(boundary, axis, side != 0),
          "sponge." + face +
              " requires an open boundary or a transverse mirror sponge with x "
              "inlet/outlet and zero normal reference velocity.");
      amrex::Box cells = domain;
      if (side == 0) {
        cells.growHi(axis, thickness - length);
      } else {
        cells.growLo(axis, thickness - length);
      }
      sponge.regions.push_back({cells, axis, side == 1, maximum_strength});
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        remaining > 0,
        "Opposite sponge thicknesses must leave an interior level-0 cell.");
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      sponge.regions.empty() || lbm3d::SpongeDefinitionValid(sponge, domain),
      "Active sponge maximum_strength values must be finite and positive.");
  return sponge;
}

// A run owns one AMReX mesh from validation through publication. Preflight
// borrows it read-only. The writer consumes its finest level's EB surface.
class PreparedGrid {
public:
  PreparedGrid(std::string& directory,
               lbm3d::input::InputSession const& session,
               lbm3d::input::ResourceLog const& resources);
  void CheckOnly(lbm3d::input::InputSession const& session,
                 lbm3d::input::ResourceLog const& resources) const;
  void WritePackage(std::string const& directory,
                    lbm3d::input::InputSession const& session,
                    lbm3d::input::ResourceLog const& resources) &&;

private:
  void PrepareLevels(lbm3d::input::ResourceLog const& resources);
  void ReportLevels(lbm3d::input::InputSession const& session) const;

  PreprocessConfig const config;
  lbm3d::preprocess::InitialGrid grid;
  lbm3d::SpongeDefinition sponge;
  std::vector<lbm3d::BodyRegion> bodies;
  std::optional<lbm3d::preprocess::EbSurface> surface;
};

PreparedGrid::PreparedGrid(std::string& directory,
                           lbm3d::input::InputSession const& session,
                           lbm3d::input::ResourceLog const& resources)
    : config(directory),
      grid(lbm3d::preprocess::InitialGrid::Build(
          config.levels, config.surfaces.empty() ? 0 : config.subdivisions,
          config.layout)) {
  auto const& preprocess_case = config.definition;
  bool const has_stl = !config.surfaces.empty();
  for (int d = 0; d < 3; ++d) {
    bool const periodic =
        preprocess_case.boundary.lo[d] == lbm3d::BoundaryCondition::Periodic;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        periodic == (preprocess_case.boundary.hi[d] ==
                     lbm3d::BoundaryCondition::Periodic) &&
            periodic == grid.Geom(0).isPeriodic(d),
        "Case boundary must match geometry.is_periodic.");
  }
  sponge = config.ReadSponge(grid.Geom(0).Domain());
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !config.coarsen || (config.layout.empty() && has_stl),
      "Solid coarsening requires fixed STL regions.");
  if ((session.Enabled() || !config.layout_output.empty()) &&
      amrex::ParallelDescriptor::IOProcessor()) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        config.layout_output.empty() || (config.layout.empty() && has_stl),
        "refinement.layout_output requires fixed STL regions.");
    CheckPackageDestination(directory, config.layout_output);
  }
  if (session.Enabled()) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        lbm3d::BoundaryLayoutValid(preprocess_case.boundary,
                                   grid.Geom(0).Domain(), grid.boxArray(0)),
        "Inlet/outlet boundary blocks need at least two cells. Increase "
        "grid.max_block_size_cells or adjust grid.blocking_factors.");
    session.Report("# grid blocks=" + std::to_string(grid.boxArray(0).size()) +
                   " workers_per_rank=" + std::to_string(config.workers));
  }

  if (grid.finestLevel() > 0)
    PrepareLevels(resources);
  lbm3d::preprocess::CheckFieldCapacity(session, grid, sponge, directory);
}

void PreparedGrid::PrepareLevels(lbm3d::input::ResourceLog const& resources) {
  auto const& preprocess_case = config.definition;
  bool const has_stl = !config.surfaces.empty();
  auto validate = [&] {
    lbm3d::case_io::ValidateGeneratedGrid(grid, preprocess_case.boundary,
                                          preprocess_case.uniform_body_force,
                                          has_stl, sponge);
  };
  validate();
  if (!has_stl)
    return;

  using lbm3d::preprocess::EbGuardFlags;
  std::optional<lbm3d::preprocess::EbValidationCache> validation;
  if (config.coarsen)
    validation.emplace(config.surfaces.size());
  auto prepare = [&](EbGuardFlags* guards) {
    return lbm3d::preprocess::PrepareEbSurface(
        config.surfaces, preprocess_case.expected_stl_triangle_count, grid,
        config.subdivisions, guards, bodies,
        validation ? &*validation : nullptr);
  };
  EbGuardFlags guards;
  if (config.coarsen)
    guards.assign(grid.boxArray(grid.finestLevel()).size(), 0);
  auto phase_start = resources.Start();
  surface.emplace(prepare(config.coarsen ? &guards : nullptr));
  resources.Report("eb_prepare", phase_start);
  bool changed = false;
  if (config.coarsen) {
    phase_start = resources.Start();
    for (int level = grid.finestLevel(); level > 0; --level) {
      auto const removed =
          lbm3d::preprocess::MarkSolidGuards(*surface, grid, level, guards);
      changed |= grid.RetainBlocks(level, guards, removed);
    }
    resources.Report("solid_coarsen", phase_start);
  }
  if (changed) {
    phase_start = resources.Start();
    validate();
    surface.reset();
    surface.emplace(prepare(nullptr));
    resources.Report("eb_rebuild", phase_start);
  }
}

void PreparedGrid::ReportLevels(
    lbm3d::input::InputSession const& session) const {
  int const n_levels = grid.finestLevel() + 1;
  if (session.Enabled() && n_levels > 1 &&
      amrex::ParallelDescriptor::IOProcessor()) {
    for (int level = 0; level < n_levels; ++level) {
      auto const& boxes = grid.boxArray(level);
      std::ostringstream line;
      line << "# refinement level=" << level
           << " dx=" << grid.Geom(level).CellSize(0)
           << " blocks=" << boxes.size() << " cells=" << boxes.numPts();
      session.Report(line.str());
    }
  }
}

void PreparedGrid::CheckOnly(lbm3d::input::InputSession const& session,
                             lbm3d::input::ResourceLog const& resources) const {
  if (surface) {
    auto const start = resources.Start();
    lbm3d::preprocess::CheckFinestTransport(session, *surface, grid);
    resources.Report("transport_check", start);
  }
  ReportLevels(session);
  session.Report("# CONFIG_OK preprocess levels=" +
                 std::to_string(grid.finestLevel() + 1));
}

void PreparedGrid::WritePackage(std::string const& directory,
                                lbm3d::input::InputSession const& session,
                                lbm3d::input::ResourceLog const& resources) && {
  ReportLevels(session);
  auto const write_start = resources.Start();
  auto const& preprocess_case = config.definition;
  int const n_levels = grid.finestLevel() + 1;
  if (n_levels > 1) {
    bool const has_stl = !config.surfaces.empty();
    auto const& force = preprocess_case.uniform_body_force;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        force.x == 0.0 && force.y == 0.0 && force.z == 0.0,
        "Fixed refinement currently requires zero body force.");
    lbm3d::preprocess::WriteLayout(config.layout_output, grid);
    // Keep the finest plans alive across the two writer callbacks.
    lbm3d::case_io::TransportLayout plan_layout;
    std::string sample_plan;
    lbm3d::case_io::FillLevel fill_surfels;
    lbm3d::RefinedTransportWrite write_transport;
    if (has_stl) {
      fill_surfels = [&](int level, amrex::BoxArray const& boxes,
                         amrex::DistributionMapping const& mapping,
                         amrex::Geometry const& level_geometry,
                         amrex::BoxArray const* covered_by_child) {
        auto stage_start = resources.Start();
        auto data = lbm3d::preprocess::BuildEbGeometry(
            *surface, n_levels - 1 - level, boxes, mapping, level_geometry,
            covered_by_child);
        // The writer visits levels coarse to fine. The final geometry and
        // transport plans own their data, so no audit needs the EB spans.
        if (!covered_by_child) {
          surface.reset();
#if defined(__GLIBC__) && !defined(LBM_PREPROCESS_DISABLE_MALLOC_TRIM)
          // Release idle geometry pages before early ranks enter the audit.
          ::malloc_trim(0);
#endif
        }
        resources.Report("eb_geometry", stage_start, -1, level);
        if (!covered_by_child) {
          stage_start = resources.Start();
          sample_plan = lbm3d::preprocess::AuditGeneratedTransport(
              data, level_geometry,
              lbm3d::preprocess::EbNeighborhood::AuditAndSample);
          plan_layout = std::move(data.plans);
          resources.Report("transport_audit", stage_start, -1, level);
          stage_start = resources.Start();
          auto const support =
              lbm3d::support::Precompute(level_geometry, level, data.fluid);
          if (support)
            lbm3d::case_io::WriteSurfaceSupport(directory, level,
                                                level_geometry, support->facets,
                                                support->tables);
          resources.Report("surface_support", stage_start, -1, level);
        }
        return std::move(data.fluid);
      };
      write_transport = [&](int level, std::string const& package_directory,
                            amrex::Geometry const& level_geometry,
                            amrex::BoxArray const& boxes,
                            amrex::DistributionMapping const& mapping) {
        auto const start = resources.Start();
        AMREX_ALWAYS_ASSERT(plan_layout.boxArray() == boxes &&
                            plan_layout.DistributionMap() == mapping);
        auto const plans = std::move(plan_layout);
        lbm3d::case_io::WriteGeneratedTransport(
            package_directory, level, config.subdivisions, level_geometry,
            plans, sample_plan);
        resources.Report("transport_write", start, -1, level);
      };
    }
    lbm3d::case_io::WriteGeneratedCasePackage(
        directory, grid,
        [&](int, amrex::MultiFab& macros,
            amrex::Geometry const& level_geometry) {
          FillInitialMacros(macros, level_geometry, preprocess_case);
        },
        preprocess_case.boundary, preprocess_case.uniform_body_force,
        fill_surfels, has_stl, write_transport,
        static_cast<unsigned>(config.write_threads), sponge,
        surface ? config.subdivisions : 0, bodies);
  } else {
    amrex::MultiFab macro_field(grid.boxArray(0), grid.DistributionMap(0), 4,
                                0);
    FillInitialMacros(macro_field, grid.Geom(0), preprocess_case);
    lbm3d::WriteCasePackage(
        directory, grid.Geom(0), macro_field, preprocess_case.boundary,
        preprocess_case.uniform_body_force, grid.blockingFactor(0),
        grid.effectiveMaxGridSize(0), sponge);
  }
  resources.Report("package_build_write", write_start);
  amrex::Print() << "CASE PACKAGE written=" << directory << '\n';
  session.FinishPackage(directory);
}

} // namespace

int main(int argc, char* argv[]) {
  int mpi_thread_level = MPI_THREAD_SINGLE;
  int const init_status =
      MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &mpi_thread_level);
  if (init_status != MPI_SUCCESS) {
    std::fprintf(stderr, "MPI_Init_thread failed with code %d.\n", init_status);
    return 1;
  }
  if (mpi_thread_level < MPI_THREAD_FUNNELED) {
    std::fprintf(stderr,
                 "exaflow preprocessing needs at least MPI_THREAD_FUNNELED.\n");
    int const abort_status = MPI_Abort(MPI_COMM_WORLD, 1);
    std::fprintf(stderr, "MPI_Abort returned code %d.\n", abort_status);
    return 1;
  }
  lbm3d::input::InputSession session(argc, argv,
                                     lbm3d::input::Stage::Preprocess,
                                     lbm3d::preprocess::ReadPreprocessOptions);
  std::string directory;
  try {
    auto const driver = lbm3d::case_io::OutputDriver();
    lbm3d::case_io::ValidateDriver(driver);
    if (session.Enabled())
      session.Report(std::string("# default_write_driver=") +
                     lbm3d::case_io::DriverName(driver));
    lbm3d::input::ResourceLog resources;
    auto const preprocess_start = resources.Start();
    PreparedGrid prepared(directory, session, resources);
    if (session.CheckOnly())
      prepared.CheckOnly(session, resources);
    else
      std::move(prepared).WritePackage(directory, session, resources);
    resources.Report("preprocess", preprocess_start);
  } catch (std::exception const& error) {
    amrex::Abort("exaflow preprocess rank " +
                 std::to_string(amrex::ParallelDescriptor::MyProc()) +
                 " failed while writing package '" + directory + "': " +
                 error.what() + ". Check the package path and case inputs.");
  }
  amrex::Finalize();
  int const finalize_status = MPI_Finalize();
  if (finalize_status != MPI_SUCCESS) {
    std::fprintf(stderr, "MPI_Finalize failed with code %d.\n",
                 finalize_status);
    return 1;
  }
  return 0;
}
