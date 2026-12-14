#include "RunPlan.H"
#include "CaseMapping.H"
#include "Checkpoint.H"
#include "PackageInitialState.H"
#include "RunDiagnostics.H"
#include "SolverInput.H"
#include "SurfelRunAdapter.H"

#include <CasePackage.H>
#include <Driver.H>
#include <FixedHierarchyDriver.H>
#include <InputSession.H>
#include <ResourceLog.H>
#include <LBM3D.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <cstdlib>
#include <functional>
#include <iomanip>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lbm3d {
namespace {
// Keep package-dependent input checks identical in preflight and execution.
// The numerical limits are owned by the core and the hierarchy driver.
void ValidateRun(LoadedCasePackage const& package,
                 SolverParameters const& parameters) {
  int const levels = LevelCount(package);
  parameters.PlanStop(levels, LevelGeometry(package, 0).CellSize(0));
  for (int level = 0; level < levels; ++level)
    LBM3D::CheckedRelaxationTime(parameters.nu, LevelGeometry(package, level));
  auto const geometry = LevelGeometry(package, 0);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      parameters.smagorinsky_cs.value_or(0.0) == 0.0 ||
          package.sponge_layout.boxes.empty(),
      "Smagorinsky LES with a Type II sponge is not supported.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !parameters.spalding_layer ||
          (!package.has_surfels && LevelCount(package) == 1 &&
           ChannelWallValid(package.boundary, geometry.Domain().length(1),
                            parameters.spalding_layer)),
      "wall.model=spalding requires one planar channel with periodic x/z "
      "and paired y walls, ny >= 2*wall.sample_layer.");
}

void ReportSingle(std::string const& directory,
                  LoadedCasePackage const& package,
                  SolverParameters const& parameters,
                  RunDiagnostics const& diagnostics, LBM3D const& solver) {
  auto const& geometry = solver.DomainGeometry();
  amrex::Print() << std::setprecision(17) << "LBM_RUN package=" << directory
                 << " version=" << package.version << " units=" << package.units
                 << " ranks=" << amrex::ParallelDescriptor::NProcs()
                 << " boxes=" << package.boxes.size()
                 << " cells=" << geometry.Domain().length(0) << ','
                 << geometry.Domain().length(1) << ','
                 << geometry.Domain().length(2)
                 << " blocking_factor=" << package.blocking_factor[0] << ','
                 << package.blocking_factor[1] << ','
                 << package.blocking_factor[2]
                 << " max_grid_size=" << package.max_grid_size[0] << ','
                 << package.max_grid_size[1] << ',' << package.max_grid_size[2]
                 << " prob_lo=" << package.prob_lo[0] << ','
                 << package.prob_lo[1] << ',' << package.prob_lo[2]
                 << " prob_hi=" << package.prob_hi[0] << ','
                 << package.prob_hi[1] << ',' << package.prob_hi[2]
                 << " boundary=";
  for (int d = 0; d < 3; ++d) {
    amrex::Print() << static_cast<int>(package.boundary.lo[d]) << ','
                   << static_cast<int>(package.boundary.hi[d])
                   << (d == 2 ? ' ' : ',');
  }
  amrex::Print() << "force=" << package.uniform_body_force.x << ','
                 << package.uniform_body_force.y << ','
                 << package.uniform_body_force.z << " nu=" << parameters.nu
                 << " dt=" << solver.TimeStep()
                 << " tau=" << solver.RelaxationTime();
  amrex::Print() << " sponge_mode="
                 << (package.sponge_layout.boxes.empty() ? "none"
                                                         : "precomputed");
  if (!package.sponge_layout.boxes.empty()) {
    amrex::Print() << " sparse_cells=" << package.sponge_layout.boxes.numPts()
                   << " sponge_overlap=rss_local_max_cap";
  }
  amrex::Print() << " metrics_interval=" << diagnostics.MetricsInterval()
                 << " field_summary=" << diagnostics.FieldSummary()
                 << " timing=" << diagnostics.Timing() << '\n';
}
void ReportRefined(std::string const& directory,
                   LoadedCasePackage const& package,
                   SolverParameters const& parameters) {
  int const level_count = LevelCount(package);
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
}

// Parse each group once, before choosing the layout or allocating AA fields.
struct SolverConfig {
  SolverInput physics = ReadSolverInput();
  MappingOptions mapping = ReadMappingOptions();
  input::ResourceLog resources;
  DiagnosticsConfig diagnostics;
  CheckpointConfig checkpoint;
  std::optional<int> load_interval;

  explicit SolverConfig(LoadedCasePackage const& package)
      : diagnostics(LevelGeometry(package, LevelCount(package) - 1)) {
    int interval;
    if (amrex::ParmParse("ibm").query("load_interval", interval))
      load_interval = interval;
    amrex::ParmParse("restart").query("path", checkpoint.restart);
    amrex::ParmParse pp("checkpoint");
    pp.query("prefix", checkpoint.prefix);
    if (pp.contains("format"))
      throw std::runtime_error(
          "Remove checkpoint.format. Checkpoints always use HDF5.");
    if (pp.query("hdf5_driver", checkpoint.driver) && checkpoint.prefix.empty())
      throw std::runtime_error(
          "checkpoint.hdf5_driver requires checkpoint.prefix");
    if (pp.query("interval", checkpoint.interval))
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          checkpoint.interval > 0 && !checkpoint.prefix.empty(),
          "checkpoint.interval requires a prefix and a positive value.");
  }
};

// The plan is independent of the lifetime of device fields and callbacks.
struct RunPlan {
  std::vector<amrex::Geometry> geometries;
  std::vector<GridLayout> layouts;
  std::vector<sample_point_detail::PointLevel> grid;
  SurfaceOptions options{};
  std::string summary;

  RunPlan(std::string const& directory, LoadedCasePackage const& package,
          SolverConfig const& config, input::InputSession const& session,
          RunDiagnostics const& diagnostics, Checkpoint const& checkpoint) {
    auto const& input = config.physics;
    auto const& resources = config.resources;
    int const count = LevelCount(package);
    if (count > 1)
      diagnostics.ValidateRefinedOptions();
    diagnostics.ValidateTimingRun(input.parameters);
    bool const feedback = input.wall == WallModel::EbSpalding;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !feedback || (package.has_surfels && count > 1),
        "wall.model=eb_spalding requires a refined fixed STL package.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        diagnostics.SurfacePath().empty() || (package.has_surfels && count > 1),
        "Surface density requires a refined Surfel case package.");
    int const load_interval = config.load_interval.value_or(0);
    if (config.load_interval) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          (package.has_surfels || (!session.Enabled() && load_interval == 0)) &&
              load_interval >= 0,
          "loads.interval_steps requires a fixed STL package and a nonnegative "
          "interval.");
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !diagnostics.Timing() || !load_interval ||
              load_interval > RunDiagnostics::timing_end_step,
          "Pure-step timing requires ibm.load_interval=0 or greater than " +
              std::to_string(RunDiagnostics::timing_end_step) + ".");
    }

    auto mapping = config.mapping;
    if (session.Enabled() && mapping.report_details) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          count == 1 && !std::getenv("LBM_FIELD_FIFO"),
          "T16 requires one level and no LBM_FIELD_FIFO.");
      if (session.CheckOnly())
        mapping.report_details = false;
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !resources.Enabled() || !diagnostics.Timing(),
        "Disable log.resource_usage for pure-step timing.");
    mapping.estimate_storage =
        (session.Enabled() && !diagnostics.Timing()) || resources.Enabled();
    mapping.report_resources = resources.Enabled();
    CaseMapper mapper(mapping);
    for (int level = 0; level < count; ++level) {
      geometries.push_back(LevelGeometry(package, level));
      layouts.push_back({LevelBoxes(package, level),
                         mapper.SelectLevel(directory, package, level)});
      if (diagnostics.HasProbes())
        grid.push_back(
            {geometries.back(), layouts.back().boxes, layouts.back().mapping});
    }
    options = {feedback, session.CheckOnly(), diagnostics.HasProbes(),
               load_interval, diagnostics.SurfacePath()};
    if (session.Enabled() && !diagnostics.Timing()) {
      summary =
          mapper.StorageSummary(checkpoint.Restarting()) + "\n" +
          ("# plan mapping=" + mapping.mode +
           (count > 1 ? std::string(" ") + LBM3D::Model::refinement : "") +
           checkpoint.Summary());
    }
  }
};

struct RunSession {
  // Observers referencing levels must be destroyed before the drivers.
  std::optional<Driver> single;
  std::optional<FixedHierarchyDriver> hierarchy;
  input::ResourceLog resources;
  RunDiagnostics diagnostics;
  Checkpoint checkpoint;
  std::optional<SurfelRunAdapter> surface;
  std::vector<LBM3D const*> levels;

  RunSession(std::string const& directory, LoadedCasePackage const& package,
             SolverConfig const& config)
      : resources(config.resources), diagnostics(config.diagnostics),
        checkpoint(directory, package, config.physics, config.checkpoint,
                   diagnostics) {}

  // The same mapped probe and wall checks run in both modes.
  void Prepare(std::string const& directory, LoadedCasePackage const& package,
               RunPlan const& plan) {
    if (package.has_surfels)
      surface.emplace(directory, package, plan.layouts, plan.geometries,
                      diagnostics.RequestedMask(), plan.options);
    diagnostics.PlanProbeInputs(plan.grid);
  }

  void Sample(bool final = false) {
    if (!diagnostics.FrameDue(levels.front()->Step(), final))
      return;
    auto const start = resources.Start();
    int const first =
        hierarchy ? diagnostics.WriteFrame(levels, hierarchy->CoveredRegions())
                  : diagnostics.WriteFrame(levels, {});
    if (surface)
      surface->WriteFrame(*levels.back(), first);
    resources.Report("frame", start, levels.front()->Step());
  }

  // Observe completed coarse steps only. A checkpoint commits the probe
  // prefix before its marker, independently of final diagnostic publication.
  void AfterStep() {
    std::optional<double> mass;
    if (diagnostics.ObservesSteps()) {
      if (hierarchy)
        mass = diagnostics.AfterStep(*hierarchy);
      else
        diagnostics.AfterStep(*levels.front());
    }
    if (surface)
      surface->AfterStep(levels, mass);
    Sample();
    if (checkpoint.Periodic())
      Save(false);
  }

  void Save(bool final) {
    auto const start = resources.Start();
    if (checkpoint.Save(levels, diagnostics, final))
      resources.Report("checkpoint", start, levels.front()->Step());
  }

  input::RunResult Execute(RunPlan&& plan, std::string const& directory,
                           LoadedCasePackage const& package,
                           SolverParameters const& parameters,
                           bool protect_files) {
    auto& geometries = plan.geometries;
    auto& layouts = plan.layouts;
    auto const init_start = resources.Start();
    double advance_start = 0;
    int const count = LevelCount(package);
    std::vector<CaseDefinition> definitions;
    for (int i = 0; i < count; ++i) {
      definitions.push_back(
          MakePackageCaseDefinition(package, directory, i, layouts[i]));
      checkpoint.Configure(definitions.back(), i);
    }
    auto initialize = [&](auto const&) {
      diagnostics.ConfigureProbeSeries(levels, protect_files);
      if (surface)
        surface->Initialize(levels);
      resources.Report(checkpoint.Restarting() ? "restore" : "initialize",
                       init_start, levels.front()->Step());
      Sample();
      advance_start = resources.Start();
    };
    bool const observe =
        diagnostics.ObservesSteps() || diagnostics.SeriesEnabled() ||
        (surface && surface->ObservesSteps()) || checkpoint.Periodic();
    auto after_step = [&](auto const&) { AfterStep(); };
    char const* reason;
    if (count == 1) {
      single.emplace(parameters, std::move(definitions.front()),
                     geometries.front(), std::move(layouts.front()));
      levels.push_back(&single->Solver());
      ReportSingle(directory, package, parameters, diagnostics,
                   single->Solver());
      std::function<void(LBM3D const&)> callback;
      if (observe)
        callback = after_step;
      reason = single->Run(callback, nullptr, initialize);
    } else {
      hierarchy.emplace(parameters, std::move(definitions),
                        std::move(geometries), std::move(layouts));
      for (int i = 0; i < count; ++i)
        levels.push_back(&hierarchy->Level(i));
      ReportRefined(directory, package, parameters);
      std::function<void(FixedHierarchyDriver const&)> callback;
      if (observe)
        callback = after_step;
      reason = hierarchy->Run(
          callback, surface ? surface->Correction() : nullptr, initialize);
    }
    auto const& solver = *levels.front();
    resources.Report("run", advance_start, solver.Step());
    Save(true);
    auto const finish_start = resources.Start();
    if (hierarchy) {
      double const mass = diagnostics.Finish(*hierarchy);
      Sample(true);
      if (surface)
        surface->Finish(levels, mass);
    } else {
      diagnostics.Finish(solver);
      Sample(true);
    }
    diagnostics.PublishFrames();
    resources.Report("finalize_outputs", finish_start, solver.Step());
    amrex::Print() << "LBM_PRECISION real_bytes=" << sizeof(amrex::Real)
                   << '\n';
    std::ostringstream done;
    done << std::setprecision(17)
         << "CASE PACKAGE completed step=" << solver.Step()
         << " time=" << solver.Time();
    if (hierarchy) {
      done << " fine_step=" << levels.back()->Step() << " level_steps=";
      for (int i = 0; i < count; ++i)
        done << (i ? "," : "") << levels[i]->Step();
    }
    amrex::Print() << done.str() << '\n';
    return {solver.Step(), solver.Time(), reason};
  }
};
} // namespace

void RunPackage(std::string const& directory, LoadedCasePackage const& package,
                input::InputSession const& session) {
  SolverConfig const config(package);
  ValidateRun(package, config.physics.parameters);
  RunSession run(directory, package, config);
  RunPlan plan(directory, package, config, session, run.diagnostics,
               run.checkpoint);
  run.Prepare(directory, package, plan);
  if (!plan.summary.empty())
    session.Report(plan.summary);
  if (session.CheckOnly())
    session.Report("# CONFIG_OK solve");
  else
    session.Finish(run.Execute(std::move(plan), directory, package,
                               config.physics.parameters, session.Enabled()));
}
} // namespace lbm3d
