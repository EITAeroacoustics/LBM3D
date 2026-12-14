#include "RunRefinedPackage.H"

#include "CaseMapping.H"
#include "Checkpoint.H"
#include "PackageInitialState.H"
#include "RunDiagnostics.H"
#include "SolverInput.H"
#include "SurfelRunAdapter.H"

#include <CasePackage.H>
#include <FixedHierarchyDriver.H>
#include <LBM3D.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <functional>
#include <iomanip>
#include <optional>
#include <sstream>
#include <utility>
#include <vector>

namespace lbm3d {

input::RunResult RunRefinedPackage(std::string const& directory,
                                   LoadedCasePackage const& package,
                                   MappingOptions const& mapping_options,
                                   SolverParameters const& parameters,
                                   bool protect_probe_files) {
  int const level_count = LevelCount(package);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      level_count >= 2, "A refined run requires at least two levels.");

  std::vector<CaseDefinition> definitions;
  std::vector<amrex::Geometry> geometries;
  std::vector<GridLayout> layouts;
  definitions.reserve(level_count);
  geometries.reserve(level_count);
  layouts.reserve(level_count);
  CaseMapper mapper(mapping_options);
  for (int level = 0; level < level_count; ++level) {
    GridLayout layout{LevelBoxes(package, level),
                      mapper.SelectLevel(directory, package, level)};
    definitions.push_back(
        MakePackageCaseDefinition(package, directory, level, layout));
    geometries.push_back(LevelGeometry(package, level));
    layouts.push_back(std::move(layout));
  }
  // Diagnostics and the Surfel adapter retain solver-state references. Declare
  // Driver storage first so both are destroyed before its referenced levels.
  std::optional<FixedHierarchyDriver> driver_storage;
  RunDiagnostics diagnostics(geometries.back());
  diagnostics.ValidateRefinedOptions();
  Checkpoint checkpoint(directory, package, parameters, diagnostics.Timing());
  for (int i = 0; i < level_count; ++i)
    checkpoint.Configure(definitions[i], i);
  SurfelRunAdapter surfel_run(directory, package, layouts, geometries,
                              diagnostics.RequestedMask());
  diagnostics.ValidateTimingRun(parameters);
  surfel_run.ValidateTimingRun(diagnostics.Timing(),
                               RunDiagnostics::timing_end_step);
  FixedHierarchyDriver& driver =
      driver_storage.emplace(parameters, std::move(definitions),
                             std::move(geometries), std::move(layouts));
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
                 << " ratio=2 nu=" << parameters.nu;
  amrex::Print() << " sponge_mode="
                 << (package.sponge_layout.boxes.empty() ? "none"
                                                         : "precomputed");
  if (!package.sponge_layout.boxes.empty()) {
    amrex::Print() << " sparse_cells=" << package.sponge_layout.boxes.numPts()
                   << " sponge_overlap=rss_local_max_cap";
  }
  amrex::Print() << '\n';
  auto sample = [&](FixedHierarchyDriver const& current, bool final = false) {
    if (diagnostics.FrameDue(current.Level(0).Step(), final)) {
      int first =
          diagnostics.WriteFrame(level_solvers, current.CoveredRegions());
      surfel_run.WriteFrame(*level_solvers.back(), first);
    }
  };
  std::function<void(FixedHierarchyDriver const&)> observe_step;
  if (diagnostics.SeriesEnabled() || diagnostics.ObservesSteps() ||
      surfel_run.ObservesSteps() || checkpoint.Periodic()) {
    observe_step = [&](FixedHierarchyDriver const& current) {
      std::optional<double> composite_mass;
      if (diagnostics.ObservesSteps()) {
        composite_mass = diagnostics.AfterStep(current);
      }
      surfel_run.AfterStep(level_solvers, composite_mass);
      sample(current);
      if (checkpoint.Periodic())
        checkpoint.Save(level_solvers, diagnostics);
    };
  }
  driver.Run(observe_step, surfel_run.Correction(),
             [&](FixedHierarchyDriver const& current) {
               diagnostics.ConfigureProbeSeries(level_solvers,
                                                protect_probe_files);
               surfel_run.Initialize(level_solvers);
               sample(current);
             });
  checkpoint.Save(level_solvers, diagnostics, true);
  double const final_composite_mass = diagnostics.Finish(driver);
  sample(driver, true);
  surfel_run.Finish(level_solvers, final_composite_mass);
  diagnostics.PublishFrames();
  amrex::Print() << "LBM_PRECISION real_bytes=" << sizeof(amrex::Real) << '\n';
  std::ostringstream step_counts;
  for (int level = 0; level < level_count; ++level) {
    step_counts << (level == 0 ? "" : ",") << driver.Level(level).Step();
  }
  amrex::Print() << "CASE PACKAGE completed step=" << driver.Level(0).Step()
                 << " time=" << driver.Level(0).Time()
                 << " fine_step=" << driver.Level(level_count - 1).Step()
                 << " level_steps=" << step_counts.str() << '\n';
  auto const& solver = driver.Level(0);
  return {solver.Step(), solver.Time(),
          StopReason(parameters, solver.Step(), solver.Time())};
}

} // namespace lbm3d
