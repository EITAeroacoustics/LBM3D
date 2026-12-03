#include "RunRefinedPackage.H"

#include "RunDiagnostics.H"
#include "SolverInput.H"

#include <CasePackage.H>
#include <Driver.H>
#include <InitialStateWriter.H>

#include <AMReX_Arena.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <iomanip>
#include <sstream>
#include <utility>
#include <vector>

namespace lbm3d {

namespace {

CaseDefinition MakeCaseDefinition(LoadedCasePackage const& package,
                                  std::string const& directory, int level,
                                  GridLayout const& layout) {
  CaseDefinition definition;
  definition.boundary = package.boundary;
  definition.uniform_body_force = package.uniform_body_force;
  definition.initial_condition = [directory, level, boxes = layout.boxes,
                                  mapping = layout.mapping](
                                     InitialStateWriter& writer) {
    amrex::MultiFab macros(boxes, mapping, 4, 0,
                           amrex::MFInfo().SetArena(amrex::The_Cpu_Arena()));
    ReadLevelInitialMacros(directory, level, macros);
    writer.FillFromMacroField(macros);
  };
  return definition;
}

} // namespace

void RunRefinedPackage(std::string const& directory,
                       LoadedCasePackage const& package, bool mapping_detail) {
  int const level_count = LevelCount(package);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      level_count >= 2, "A refined run requires at least two levels.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !package.has_surfels && package.uniform_body_force.x == 0.0 &&
          package.uniform_body_force.y == 0.0 &&
          package.uniform_body_force.z == 0.0,
      "Fixed refinement currently requires zero body force and no Surfels.");
  for (int d = 0; d < 3; ++d) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        package.boundary.lo[d] == BoundaryCondition::Periodic &&
            package.boundary.hi[d] == BoundaryCondition::Periodic,
        "Fixed refinement currently requires all periodic boundaries.");
  }

  std::vector<CaseDefinition> definitions;
  std::vector<amrex::Geometry> geometries;
  std::vector<GridLayout> layouts;
  std::vector<amrex::Box> covered_regions;
  definitions.reserve(level_count);
  geometries.reserve(level_count);
  layouts.reserve(level_count);
  covered_regions.reserve(level_count - 1);
  for (int level = 0; level < level_count; ++level) {
    GridLayout layout{LevelBoxes(package, level),
                      SelectLevelMapping(package, level, mapping_detail),
                      level == 0};
    definitions.push_back(
        MakeCaseDefinition(package, directory, level, layout));
    geometries.push_back(LevelGeometry(package, level));
    layouts.push_back(std::move(layout));
    if (level > 0) {
      covered_regions.push_back(
          package.refined_levels[level - 1].coarse_region);
    }
  }

  amrex::AmrInfo mesh_info;
  mesh_info.blocking_factor = {package.blocking_factor};
  mesh_info.max_grid_size = {package.max_grid_size};
  auto const parameters = ReadSolverParameters();
  RunDiagnostics diagnostics;
  diagnostics.ValidateRefinedOptions();
  RefinedDriver driver(parameters, std::move(definitions),
                       std::move(geometries), mesh_info, std::move(layouts),
                       std::move(covered_regions));
  std::vector<LBM3D const*> level_solvers;
  level_solvers.reserve(level_count);
  for (int level = 0; level < level_count; ++level) {
    level_solvers.push_back(&driver.Level(level));
  }

  std::ostringstream cell_counts;
  for (int level = 0; level < level_count; ++level) {
    cell_counts << (level == 0 ? "" : ",")
                << LevelBoxes(package, level).numPts();
  }
  amrex::Print() << std::setprecision(17)
                 << "LBM_RUN_REFINED package=" << directory
                 << " version=" << package.version << " units=" << package.units
                 << " ranks=" << amrex::ParallelDescriptor::NProcs()
                 << " levels=" << level_count
                 << " level_cells=" << cell_counts.str()
                 << " ratio=2 nu=" << parameters.nu << '\n';
  driver.Run([&](RefinedDriver const&) {
    if (diagnostics.ObservesSteps()) {
      diagnostics.AfterStep(level_solvers, driver.CoveredRegions());
    }
  });
  diagnostics.Finish(level_solvers, driver.CoveredRegions());
  amrex::Print() << "LBM_PRECISION real_bytes=" << sizeof(amrex::Real) << '\n';
  std::ostringstream step_counts;
  for (int level = 0; level < level_count; ++level) {
    step_counts << (level == 0 ? "" : ",") << driver.Level(level).Step();
  }
  amrex::Print() << "CASE PACKAGE completed step=" << driver.Level(0).Step()
                 << " time=" << driver.Level(0).Time()
                 << " fine_step=" << driver.Level(1).Step()
                 << " level_steps=" << step_counts.str() << '\n';
}

} // namespace lbm3d
