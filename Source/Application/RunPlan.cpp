#include "RunPlan.H"
#include "CaseMapping.H"
#include "Checkpoint.H"
#include "PackageInitialState.H"
#include "RunDiagnostics.H"
#include "SolverInput.H"
#include "SurfelRunAdapter.H"
#if LBM_ENABLE_TEST_HOOKS
#include <VelocityObserver.H>
#endif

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
#include <memory>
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
  SolverInput physics;
  MappingOptions mapping;
  input::ResourceLog resources;
  DiagnosticsConfig diagnostics;
  CheckpointConfig checkpoint;
  std::optional<int> load_interval;
  bool user_mode;
  bool check_only;
};

SolverConfig ReadSolverConfig(LoadedCasePackage const& package,
                              input::InputSession const& session) {
  SolverConfig config{
      ReadSolverInput(),
      ReadMappingOptions(),
      {},
      DiagnosticsConfig(LevelGeometry(package, LevelCount(package) - 1),
                        session.Enabled() ? &session.Outputs() : nullptr),
      {},
      {},
      session.Enabled(),
      session.CheckOnly()};
  auto& checkpoint = config.checkpoint;
  int interval;
  if (amrex::ParmParse("ibm").query("load_interval", interval))
    config.load_interval = interval;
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
  return config;
}

// The plan is independent of the lifetime of device fields and callbacks.
struct RunPlan {
  CheckpointPlan checkpoint;
  std::vector<amrex::Geometry> geometries;
  std::vector<GridLayout> layouts;
  std::vector<sample_point_detail::PointLevel> grid;
  SurfaceOptions options{};
  std::string summary;

  RunPlan(std::string const& directory, LoadedCasePackage const& package,
          SolverConfig const& config)
      : checkpoint(directory, package, config.physics, config.checkpoint,
                   config.diagnostics) {
    auto const& diagnostics = config.diagnostics;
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
        diagnostics.surface_path.empty() || (package.has_surfels && count > 1),
        "Surface density requires a refined Surfel case package.");
    int const load_interval = config.load_interval.value_or(0);
    if (config.load_interval) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          (package.has_surfels || (!config.user_mode && load_interval == 0)) &&
              load_interval >= 0,
          "loads.interval_steps requires a fixed STL package and a nonnegative "
          "interval.");
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !diagnostics.timing || !load_interval ||
              load_interval > DiagnosticsConfig::timing_end_step,
          "Pure-step timing requires ibm.load_interval=0 or greater than " +
              std::to_string(DiagnosticsConfig::timing_end_step) + ".");
    }

    auto mapping = config.mapping;
    if (config.user_mode && mapping.report_details) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          count == 1 && !std::getenv("LBM_FIELD_FIFO"),
          "T16 requires one level and no LBM_FIELD_FIFO.");
      if (config.check_only)
        mapping.report_details = false;
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !resources.Enabled() || !diagnostics.timing,
        "Disable log.resource_usage for pure-step timing.");
    mapping.estimate_storage =
        (config.user_mode && !diagnostics.timing) || resources.Enabled();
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
    options = {feedback, config.check_only, diagnostics.HasProbes(),
               load_interval, diagnostics.surface_path};
    if (config.user_mode && !diagnostics.timing) {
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
  CheckpointPlan const& checkpoint;
  CheckpointWriter writer;
  std::unique_ptr<SurfelRunAdapter> surface;
  std::vector<LBM3D const*> levels;

  RunSession(SolverConfig const& config, CheckpointPlan const& restart,
             DiagnosticInputs& inputs,
             std::unique_ptr<SurfelRunAdapter> adapter)
      : resources(config.resources),
        diagnostics(config.diagnostics, inputs, config.user_mode),
        checkpoint(restart), writer(restart), surface(std::move(adapter)) {}

  // Read only rank-local descriptors. These payloads are part of the arena
  // totals and must not be added to allocator reservations.
  void ReportStorage() const {
    if (!resources.Enabled())
      return;
    for (int level = 0; level < levels.size(); ++level) {
      auto const local = levels[level]->StorageBytes();
      FixedHierarchyDriver::InterfaceStorage seam{};
      if (level + 1 < levels.size())
        seam = hierarchy->InterfaceBytes(level);
      amrex::AllPrint()
          << "LBM_STORAGE rank=" << amrex::ParallelDescriptor::MyProc()
          << " level=" << level << " aa_bytes=" << local.populations
          << " halo_device_bytes=" << local.halo_per_space
          << " halo_pinned_bytes=" << local.halo_per_space
          << " sponge_bytes=" << local.sponge
          << " interface_field_bytes=" << seam.fields
          << " interface_device_buffer_bytes=" << seam.exchange_per_space
          << " interface_pinned_buffer_bytes=" << seam.exchange_per_space
          << " odd_links=" << seam.odd_links
          << " odd_link_bytes=" << seam.odd_bytes << '\n';
    }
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
    if (writer.Save(levels, diagnostics, final))
      resources.Report("checkpoint", start, levels.front()->Step());
  }

  input::RunResult Execute(RunPlan& plan, std::string const& directory,
                           LoadedCasePackage const& package,
                           SolverParameters const& parameters) {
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
      diagnostics.InitializeObservers(levels);
      ReportStorage();
      if (surface) {
        auto const start = resources.Start();
        resources.Report("before_ibm", start);
        surface->Initialize(levels);
        resources.Report("ibm_plan", start);
      }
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
  auto const config = ReadSolverConfig(package, session);
  ValidateRun(package, config.physics.parameters);
  RunPlan plan(directory, package, config);
  // Prepare the same geometry and probe ownership before allocating AA fields.
  // The mask outlives both the observer and the optional Surfel adapter.
  DiagnosticInputs inputs;
  std::unique_ptr<SurfelRunAdapter> surface;
  if (package.has_surfels) {
    auto const start = config.resources.Start();
    surface = std::make_unique<SurfelRunAdapter>(
        directory, package, plan.layouts, plan.geometries,
        config.diagnostics.needs_mask ? &inputs.mask : nullptr, plan.options);
    if (!config.check_only)
      config.resources.Report("surface_read", start);
  }
  inputs.Prepare(config.diagnostics, plan.grid);
#if LBM_ENABLE_TEST_HOOKS
  // The external consumer shares the real preflight and execution path.
  // It reads one valid fluid cell, outside EB2 and pure-step timing runs.
  amrex::ParmParse test_input("test");
  if (test_input.contains("observer_cell")) {
    amrex::Vector<int> coord;
    test_input.getarr("observer_cell", coord);
    if (coord.size() != 4 || coord[0] < 0 || coord[0] >= LevelCount(package) ||
        package.has_surfels || config.diagnostics.timing)
      throw std::runtime_error("test.observer_cell requires level i j k on a "
                               "non-EB2 case without timing.");
    amrex::IntVect const cell(coord[1], coord[2], coord[3]);
    if (!LevelBoxes(package, coord[0]).contains(cell))
      throw std::runtime_error(
          "test.observer_cell is outside the requested level.");
    inputs.observers.push_back(
        std::make_unique<test::VelocityObserver>(coord[0], cell));
  }
#endif
  if (!plan.summary.empty())
    session.Report(plan.summary);
  if (config.check_only) {
    session.Report("# CONFIG_OK solve");
    return;
  }
  RunSession run(config, plan.checkpoint, inputs, std::move(surface));
  session.Finish(
      run.Execute(plan, directory, package, config.physics.parameters));
}
} // namespace lbm3d
