#include "RunPlan.H"
#include "SurfacePlan.H"
#include "GridMappingPlan.H"
#include "Checkpoint.H"
#include "PackageInitialState.H"
#include "RunDiagnostics.H"
#include "VolumeTiles.H"
#include <ArrayBudget.H>
#include <CollectiveCallback.H>
#include "StateMetrics.H"
#include "SolverInput.H"
#include "SurfelRunAdapter.H"
#if LBM_ENABLE_TEST_HOOKS
#include <TestObservers.H>
#endif

#include <CaseInput.H>
#include <RunControl.H>
#include <SingleLevelDriver.H>
#include <FixedHierarchyDriver.H>
#include <InputSession.H>
#include <ResourceLog.H>
#include <ReflectedTransportCorrection.H>
#include <LBM3D.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <iomanip>
#include <limits>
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
void ValidateRun(CaseInput const& source, SolverInput const& input,
                 input::InputSession const& session, bool report) {
  auto const& parameters = input.parameters;
  std::ostringstream summary;
  input.Model().ValidatePackage(source, parameters.nu,
                                report ? &summary : nullptr);
  if (report)
    session.Report(summary.str());
}

void ReportSponge(amrex::Print& out, LoadedCasePackage const& package) {
  out << " sponge_mode="
      << (package.sponge_layout.boxes.empty() ? "none" : "precomputed");
  if (!package.sponge_layout.boxes.empty()) {
    out << " sparse_cells=" << package.sponge_layout.boxes.numPts()
        << " sponge_overlap=rss_local_max_cap";
  }
}

void ReportSingle(std::string const& directory,
                  LoadedCasePackage const& package,
                  SolverParameters const& parameters,
                  RunDiagnostics const& diagnostics, LBM3D const& solver) {
  auto const& geometry = solver.DomainGeometry();
  amrex::Print out;
  out << std::setprecision(17) << "LBM_RUN package=" << directory
      << " version=" << package.version << " units=" << package.units
      << " ranks=" << amrex::ParallelDescriptor::NProcs()
      << " boxes=" << package.boxes.size()
      << " cells=" << geometry.Domain().length(0) << ','
      << geometry.Domain().length(1) << ',' << geometry.Domain().length(2)
      << " blocking_factor=" << package.blocking_factor[0] << ','
      << package.blocking_factor[1] << ',' << package.blocking_factor[2]
      << " max_grid_size=" << package.max_grid_size[0] << ','
      << package.max_grid_size[1] << ',' << package.max_grid_size[2]
      << " prob_lo=" << package.prob_lo[0] << ',' << package.prob_lo[1] << ','
      << package.prob_lo[2] << " prob_hi=" << package.prob_hi[0] << ','
      << package.prob_hi[1] << ',' << package.prob_hi[2] << " boundary=";
  for (int d = 0; d < 3; ++d) {
    out << static_cast<int>(package.boundary.lo[d]) << ','
        << static_cast<int>(package.boundary.hi[d]) << (d == 2 ? ' ' : ',');
  }
  out << "force=" << package.uniform_body_force.x << ','
      << package.uniform_body_force.y << ',' << package.uniform_body_force.z
      << " nu=" << parameters.nu << " dt=" << solver.TimeStep()
      << " tau=" << solver.RelaxationTime();
  ReportSponge(out, package);
  out << " metrics_interval=" << diagnostics.MetricsInterval()
      << " field_summary=" << diagnostics.FieldSummary()
      << " timing=" << diagnostics.Timing() << '\n';
}

void ReportRefined(std::string const& directory,
                   LoadedCasePackage const& package,
                   SolverParameters const& parameters) {
  int const level_count = LevelCount(package);
  amrex::Print out;
  out << std::setprecision(17) << "LBM_RUN_REFINED package=" << directory
      << " version=" << package.version << " units=" << package.units
      << " ranks=" << amrex::ParallelDescriptor::NProcs()
      << " levels=" << level_count << " level_cells=";
  for (int level = 0; level < level_count; ++level)
    out << (level == 0 ? "" : ",") << LevelBoxes(package, level).numPts();
  out << " ratio=2 nu=" << parameters.nu;
  ReportSponge(out, package);
  out << '\n';
}

// Parse each group once, before choosing the layout or allocating AA fields.
struct RunConfig {
  SolverInput physics;
  PartitionOptions partition;
  input::ResourceLog resources;
  DiagnosticsConfig diagnostics;
  CheckpointConfig checkpoint;
  bool user_mode;
  bool check_only;
};

RunConfig ReadRunConfig(CaseInput const& source,
                        input::InputSession const& session) {
  RunConfig config{
      ReadSolverInput(),
      ReadPartitionOptions(),
      {},
      DiagnosticsConfig(source.geometries.back(),
                        session.Enabled() ? &session.Outputs() : nullptr),
      {},
      session.Enabled(),
      session.CheckOnly()};
  config.diagnostics.report_storage = config.resources.Enabled();
  auto& checkpoint = config.checkpoint;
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
  detail::RunWindow const window;
  std::vector<amrex::Geometry> geometries;
  std::vector<GridLayout> layouts;
  PhysicsParameters physics;
  SurfaceOptions surface_options{};
  SurfaceRun sampling;
  bool reuse_surface = false;
  std::string summary;

  RunPlan(CaseInput& source, RunConfig const& config)
      : checkpoint(source, config.physics, config.checkpoint,
                   config.diagnostics),
        window(config.physics.parameters, checkpoint.StartStep(),
               LevelCount(source.package),
               source.geometries.front().CellSize(0)),
        physics(config.physics.Model().Parameters()) {
    // Checkpoint identity has consumed the only copy needed during startup.
    amrex::Vector<char>{}.swap(source.header);
    auto const& directory = source.directory;
    auto const& package = source.package;
    auto const& diagnostics = config.diagnostics;
    auto const& input = config.physics;
    auto const& resources = config.resources;
    int const count = window.levels;
    checkpoint.CheckRestartArchives(source, diagnostics);
    geometries = std::move(source.geometries);
    checkpoint.CheckPlannedOutputs(
        window.stop, input.parameters.wall_time_limit_s > 0, diagnostics);
    if (count > 1)
      diagnostics.ValidateRefinedOptions();
    diagnostics.ValidateTimingRun(input.parameters);
    if (diagnostics.open_mass_balance &&
        (!HasOpenBoundary(package.boundary) || diagnostics.timing))
      throw std::runtime_error("log.open_mass_balance requires an open "
                               "boundary and timing disabled.");
    bool const planar = count == 1 && physics.planar_wall.has_value();
    if (diagnostics.planar_profile_interval > 0 && !planar)
      throw std::runtime_error("log.planar_profile_interval_steps requires "
                               "single-level wall.model=spalding");
    bool const eb = input.Model().wall == WallModel::EbWmles;
    if (!diagnostics.wall_path.empty() &&
        (!eb || diagnostics.wall_interval == 0))
      throw std::runtime_error("wall.output requires wall.model=eb_wmles and "
                               "positive log.wall_interval_steps.");
    if (diagnostics.wall_interval > 0 && !planar && !eb)
      throw std::runtime_error(
          "log.wall_interval_steps requires planar spalding or eb_wmles");
    surface_options = ReadSurfaceOptions(package, diagnostics, config.user_mode,
                                         config.check_only);
    if (eb) {
      surface_options.wall = input.Model().eb;
      surface_options.wall_interval = diagnostics.wall_interval;
      surface_options.wall_path = diagnostics.wall_path;
    }
    auto partition = config.partition;
    if (config.user_mode && partition.report_details) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          count == 1 && !std::getenv("LBM_FIELD_FIFO"),
          "T16 requires one level and no LBM_FIELD_FIFO.");
      if (config.check_only)
        partition.report_details = false;
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !resources.Enabled() || !diagnostics.timing,
        "Disable log.resource_usage for pure-step timing.");
    partition.estimate_storage =
        (config.user_mode && !diagnostics.timing) || resources.Enabled();
    partition.report_resources = resources.Enabled();
    GridMappingPlan mapping_plan(partition);
    for (int level = 0; level < count; ++level) {
      layouts.push_back({LevelBoxes(package, level),
                         mapping_plan.SelectLevel(directory, package, level)});
    }
    if (config.user_mode && !diagnostics.timing) {
      summary =
          mapping_plan.StorageSummary(checkpoint.Restarting()) + "\n" +
          ("# plan mapping=" + partition.mode +
           (count > 1 ? std::string(" ") + LBM3D::Model::refinement : "") +
           checkpoint.Summary());
    }
    sampling.enabled = amrex::ParmParse("surface_sampling").contains("output");
    bool const series = diagnostics.series_interval > 0 &&
                        !surface_options.density_path.empty();
    int const start = window.start;
    sampling.stop = window.stop.end;
    sampling.known_end = window.stop.KnownEnd();
    reuse_surface = series && sampling.stop > start;
    if (sampling.enabled) {
      sampling.report_storage = resources.Enabled();
      if (diagnostics.timing)
        throw std::runtime_error("surface_sampling incompatible with timing");
      surface_options.check_points = true;
      sampling.verify_only = config.check_only || (checkpoint.Restarting() &&
                                                   sampling.stop == start);
    }
  }
};

// Only arrays whose lifetimes overlap are added. The initial macros are
// reused level by level and are absent on restart. The AA user budget
// remains independent of this physical capacity check.
void CheckLayoutCapacity(RunPlan const& plan, VolumeRequest const& volume,
                         ArrayCapacity samples, std::size_t locations,
                         bool report) {
  using A = ArrayCapacity;
  std::size_t aa = 0, init = 0, staging = 0;
  for (auto const& layout : plan.layouts) {
    if (volume.format == VolumeFormat::Plotfile &&
        !FitsPlotfileExtrema(layout.boxes.size()))
      throw std::overflow_error("Too many boxes for Plotfile min/max offsets");
    std::size_t macro = 0, scratch = 0;
    for (int i = 0; i < layout.boxes.size(); ++i) {
      if (layout.mapping[i] != amrex::ParallelDescriptor::MyProc())
        continue;
      auto const& box = layout.boxes[i];
      IncludeVolumeStaging(staging, volume.format, box);
      aa = A::Sum(aa, GridMappingPlan::PopulationBytes(box));
      if (!plan.checkpoint.Restarting()) {
        auto const bytes = GridMappingPlan::InitialMacroBytes(box.numPts());
        macro = A::Sum(macro, bytes);
#ifdef AMREX_USE_GPU
        scratch = std::max(scratch, bytes);
#endif
      }
    }
    // CPU reads the host level directly. GPU stages at most one FAB.
    samples.host = std::max(samples.host, A::Sum(locations, macro));
    init = std::max(init, A::Sum(aa, scratch));
  }
  if (volume.format != VolumeFormat::Xdmf) {
    namespace pd = amrex::ParallelDescriptor;
    detail::CollectiveCallback(
        pd::Communicator(), "volume budget", plan.window.start, [&] {
          if (staging > A::limit || staging > volume.MaxBytes())
            throw std::runtime_error(
                "Volume staging budget exceeded: " + std::to_string(staging) +
                " > " + std::to_string(volume.MaxBytes()));
        });
    if (report)
      amrex::AllPrint() << "LBM_VOLUME_CAPACITY rank=" << pd::MyProc()
                        << " staging_bytes=" << staging
                        << " max_staging_bytes=" << volume.MaxBytes() << '\n';
  }
  samples.device = std::max(init, A::Sum(samples.device, aa));
  detail::CheckArrayBudget(samples, report, "layout");
}

void LogCapacity(amrex::AllPrint& log, char const* prefix,
                 ArrayCapacity const& capacity) {
  auto const bytes = capacity.Physical();
  log << ' ' << prefix << "host_bytes=" << bytes.HostBytes() << ' ' << prefix
      << "pinned_subset_bytes=" << bytes.pinned << ' ' << prefix
      << "device_bytes=" << bytes.device;
}

struct RunSession {
  // Observers referencing levels must be destroyed before the drivers.
  std::optional<SingleLevelDriver> single;
  std::optional<FixedHierarchyDriver> hierarchy;
  input::ResourceLog resources;
  StepObserver::Levels levels;
  ArrayCapacity sampling_capacity;
  RunDiagnostics diagnostics;
  CheckpointPlan const& checkpoint;
  CheckpointWriter writer;
  unsigned checked_parities = 0;
  std::unique_ptr<SurfelRunAdapter> surface;
  CentroidBudget* const surface_budget;
  bool const balance;
  int first_step = 0;
  double initial_mass = 0.;

  RunSession(RunConfig const& config, RunPlan const& plan,
             PreparedDiagnostics& prepared,
             std::unique_ptr<SurfelRunAdapter> adapter)
      : resources(config.resources),
        sampling_capacity(prepared.sampling_capacity),
        diagnostics(config.diagnostics, prepared, levels, config.user_mode),
        checkpoint(plan.checkpoint), writer(plan.checkpoint),
        surface(std::move(adapter)),
        surface_budget(plan.reuse_surface ? &prepared.centroid_budget
                                          : nullptr),
        balance(config.diagnostics.open_mass_balance) {}

  // Fixed fields and staging are counted once. AA launch groups and IBM
  // load buffers can appear after the first use of an execution path.
  LevelPayload fixed;
  std::size_t PlanDeviceBytes() const {
    std::size_t plans = 0;
    for (auto const* level : levels)
      plans = ArrayCapacity::Sum(plans, level->PlanDeviceBytes());
    return plans;
  }
  ArrayCapacity SolverCapacity(std::size_t plans, bool bound) const {
    ArrayCapacity total{0, fixed.reserved_pinned,
                        ArrayCapacity::Sum(fixed.reserved_device, plans)};
    if (bound && surface && surface->Correction()) {
      auto const ibm = surface->Correction()->StorageCapacity();
      total.Add({ibm.host, ibm.pinned, ibm.device});
      total.Add({0, 0, surface->FluidPlanBytes(true)});
    }
    return total;
  }
  void CheckBoundCapacity(char const* phase, bool bound = true) const {
    // The sampling plan includes transient geometry and binding work.
    // Keep it distinct from retained arrays and from Arena observations.
    auto const plans = PlanDeviceBytes();
    auto const solver = SolverCapacity(plans, bound);
    auto total = solver;
    total.Add(sampling_capacity);
    detail::CheckArrayBudget(total, resources.Enabled(), phase);
    if (resources.Enabled()) {
      amrex::AllPrint log;
      log << "LBM_PHASE_CAPACITY phase=" << phase
          << " rank=" << amrex::ParallelDescriptor::MyProc();
      LogCapacity(log, "solver_", solver);
      LogCapacity(log, "sampling_plan_", sampling_capacity);
      log << '\n';
    }
    if (bound && resources.Enabled())
      ReportPayload(phase, plans);
  }
  void ReportPayload(char const* phase, std::size_t plans) const {
    ibm::ReflectedTransportCorrection::LocalStorage transport{};
    if (surface && surface->Correction())
      transport = surface->Correction()->StorageBytes();
    auto const fluid = surface ? surface->FluidPlanBytes(false) : 0;
    auto const ibm_device = ArrayCapacity::Sum(transport.device, fluid);
    ArrayCapacity const ibm{transport.host, transport.pinned, ibm_device};
    ArrayCapacity total{0, fixed.pinned,
                        ArrayCapacity::Sum(fixed.device, plans)};
    total.Add(ibm);
    amrex::AllPrint log;
    log << "LBM_PAYLOAD phase=" << phase
        << " rank=" << amrex::ParallelDescriptor::MyProc();
#ifdef AMREX_USE_GPU
    log << " device_bytes=" << total.device << " pinned_bytes=" << total.pinned
        << " level_plan_device_bytes=" << plans
        << " ibm_host_bytes=" << ibm.host << " ibm_device_bytes=" << ibm.device
        << " fluid_plan_device_bytes=" << fluid
        << " ibm_pinned_bytes=" << ibm.pinned << '\n';
#else
    log << " host_bytes=" << total.Physical().host
        << " level_plan_host_bytes=" << plans
        << " ibm_host_bytes=" << ibm.Physical().host
        << " fluid_plan_host_bytes=" << fluid << '\n';
#endif
  }

  double FluidMass() {
    double const mass = diagnostics.LatticeMass(
        *levels.front(), hierarchy ? &*hierarchy : nullptr);
    return surface ? surface->FluidMass(levels, mass) : mass;
  }

  void FlushMass() {
    auto const& base = *levels.front();
    int const end = base.Step();
    if (end == first_step)
      return;
    double const mass = FluidMass();
    auto const terms = base.TakeOpenMass();
    double const duration = (end - first_step) * base.TimeStep();
    double const net = terms.incoming - terms.outgoing;
    double const residual =
        (mass - initial_mass) - net - terms.replacement - terms.sponge;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        end > first_step && initial_mass > 0. && mass > 0. &&
            std::isfinite(residual),
        "Nonfinite open-boundary mass balance or invalid interval.");
    amrex::Print() << std::setprecision(17)
                   << "LBM_OPEN_MASS begin=" << first_step << " end=" << end
                   << " duration=" << duration << " initial=" << initial_mass
                   << " final=" << mass << " incoming=" << terms.incoming
                   << " outgoing=" << terms.outgoing
                   << " net_rate=" << net / duration
                   << " replacement=" << terms.replacement
                   << " sponge=" << terms.sponge << " residual=" << residual
                   << " relative_residual=" << residual / initial_mass << '\n';
    first_step = end;
    initial_mass = mass;
  }

  void CheckOutputs(char const* phase, ArrayCapacity const& grid,
                    ArrayCapacity const& mesh) const {
    // Aggregate coexisting owners on this rank. The native surface frame
    // includes its shared tables, so do not add the sampling envelope.
    auto total = SolverCapacity(PlanDeviceBytes(), true);
    auto const archive = writer.RetainedBytes();
    total.Add(grid);
    total.Add(mesh);
    total.Add({archive});
    detail::CheckArrayBudget(total, false, phase);
    if (resources.Enabled()) {
      amrex::AllPrint log;
      log << "LBM_OUTPUT_CAPACITY phase=" << phase
          << " rank=" << amrex::ParallelDescriptor::MyProc()
          << " step=" << levels.front()->Step();
      LogCapacity(log, "grid_", grid);
      LogCapacity(log, "surface_", mesh);
      log << " archive_host_bytes=" << archive;
      LogCapacity(log, "", total);
      log << '\n';
    }
  }

  void CheckRetained(char const* phase) const {
    CheckOutputs(phase, diagnostics.GridStorage(),
                 surface ? surface->FrameStorage() : ArrayCapacity{});
  }

  void Sample(bool final = false) {
    if (!diagnostics.FrameDue(levels.front()->Step(), final))
      return;
    auto const start = resources.Start();
    int const first = hierarchy
                          ? diagnostics.WriteFrame(hierarchy->CoveredRegions())
                          : diagnostics.WriteFrame({});
    if (surface)
      surface->WriteFrame(*levels.back(), first, surface_budget);
    if (first == levels.front()->Step())
      CheckRetained("frame");
    resources.Report("frame", start, levels.front()->Step());
  }

  // Observe completed coarse steps only. A checkpoint commits the probe
  // prefix before its marker, independently of final diagnostic publication.
  void AfterStep() {
    writer.Poll();
    std::optional<double> mass;
    if (diagnostics.StepInterval() > 0) {
      if (hierarchy)
        mass = diagnostics.AfterStep(*hierarchy);
      else
        diagnostics.AfterStep(*levels.front());
    }
    if (surface)
      surface->AfterStep(levels, mass);
    if (balance && diagnostics.Sampled(levels.front()->Step()))
      FlushMass();
    Sample();
    if (checkpoint.Periodic())
      Save(false);
  }

  void Save(bool final) {
    auto const start = resources.Start();
    if (balance && writer.Due(levels.front()->Step(), final))
      FlushMass();
    bool const saved = writer.Save(levels, diagnostics, final);
    if (saved)
      resources.Report("checkpoint", start, levels.front()->Step());
    // All ranks select the same boundaries, including empty owners. Both
    // AA parities can change the size of the caller-owned archive buffer.
    if (saved && !final) {
      unsigned const parity = 1u << (levels.front()->Step() & 1);
      if (!(checked_parities & parity)) {
        CheckRetained("checkpoint");
        checked_parities |= parity;
      }
    }
  }

  input::RunResult Execute(RunPlan& plan, std::string const& directory,
                           LoadedCasePackage const& package,
                           SolverParameters const& parameters) {
    auto& geometries = plan.geometries;
    auto& layouts = plan.layouts;
    auto const init_start = resources.Start();
    double advance_start = 0;
    int const count = LevelCount(package);
    levels.reserve(count);
    std::vector<CaseDefinition> definitions;
    definitions.reserve(count);
    for (int i = 0; i < count; ++i) {
      definitions.push_back(
          MakePackageCaseDefinition(package, directory, i, layouts[i],
                                    surface ? surface->RestCells(i) : nullptr));
      checkpoint.Configure(definitions.back(), i);
    }
    auto initialize = [&](auto const&) {
      {
        for (int level = 0; level < levels.size(); ++level) {
          auto const bytes = PrintLevelStorage(
              *levels[level], level, hierarchy ? &*hierarchy : nullptr,
              resources.Enabled());
          fixed.reserved_device =
              ArrayCapacity::Sum(fixed.reserved_device, bytes.reserved_device);
          fixed.reserved_pinned =
              ArrayCapacity::Sum(fixed.reserved_pinned, bytes.reserved_pinned);
          fixed.device = ArrayCapacity::Sum(fixed.device, bytes.device);
          fixed.pinned = ArrayCapacity::Sum(fixed.pinned, bytes.pinned);
        }
      }
      CheckBoundCapacity("prebind", false);
      diagnostics.InitializeObservers();
      if (surface) {
        auto const start = resources.Start();
        resources.Report("before_ibm", start);
        surface->Initialize(levels);
        resources.Report("ibm_plan", start);
      }
      if (balance) {
        // Nested patches stay inside their parent. Only L0 intersects the
        // physical open faces and carries sparse Type II absorption.
        first_step = levels.front()->Step();
        initial_mass = FluidMass();
        levels.front()->BeginOpenMass();
      }
      resources.Report(checkpoint.Restarting() ? "restore" : "initialize",
                       init_start, levels.front()->Step());
      CheckBoundCapacity("initialize");
      resources.BeginRun();
      Sample();
      advance_start = resources.Start();
    };
    int const interval = diagnostics.StepInterval();
    int const series_interval = diagnostics.SeriesInterval();
    bool const observe_surface = surface && surface->ObservesSteps();
    bool const observe = interval > 0 || series_interval > 0 ||
                         observe_surface || checkpoint.Periodic();
    // Only load and wall sampling need a surface callback between outputs.
    // The wall clock is polled independently of this schedule.
    detail::ObserverSchedule const schedule(
        observe_surface || balance ? 1 : interval, series_interval,
        checkpoint.FirstPeriodicStep(plan.window.stop.end));
    auto run = [&](auto& driver, PopulationStepCorrection* correction) {
      detail::RunControl::Bind(driver, plan.window, schedule);
      if (!observe)
        return driver.Run({}, correction, initialize);
      return driver.Run([this](auto const&) { AfterStep(); }, correction,
                        initialize);
    };
    char const* reason;
    if (count == 1) {
      single.emplace(parameters, plan.physics, std::move(definitions.front()),
                     geometries.front(), std::move(layouts.front()));
      levels.push_back(&single->Solver());
      ReportSingle(directory, package, parameters, diagnostics,
                   single->Solver());
      reason = run(*single, nullptr);
    } else {
      hierarchy.emplace(parameters, plan.physics, std::move(definitions),
                        std::move(geometries), std::move(layouts));
      for (int i = 0; i < count; ++i)
        levels.push_back(&hierarchy->Level(i));
      ReportRefined(directory, package, parameters);
      reason = run(*hierarchy, surface ? surface->Correction() : nullptr);
    }
    auto const& solver = *levels.front();
    writer.Drain();
    resources.Report("run", advance_start, solver.Step());
    CheckBoundCapacity("run");
    if (checked_parities || diagnostics.SeriesEnabled())
      CheckRetained("run");
    Save(true);
    // The last save releases periodic scratch even when the current step
    // was already published. A terminal snapshot is a separate lifetime.
    if (checked_parities)
      CheckRetained("released");
    auto const finish_start = resources.Start();
    double mass = 0.;
    if (hierarchy)
      mass = diagnostics.Finish(*hierarchy);
    else
      diagnostics.Finish(solver);
    bool const snapshot = !diagnostics.SeriesEnabled();
    if (snapshot && diagnostics.HasGridFields())
      CheckOutputs("snapshot", diagnostics.GridStorage(), {});
    Sample(true);
    if (hierarchy && surface) {
      surface->Finish(levels, mass);
      if (snapshot && !plan.surface_options.density_path.empty())
        CheckOutputs("surface_snapshot", {}, surface->FrameStorage());
    }
    if (balance)
      FlushMass();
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

void RunPackage(CaseInput&& source, input::InputSession const& session) {
  auto const& directory = source.directory;
  auto const& package = source.package;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !source.header.empty() &&
          source.geometries.size() == std::size_t(LevelCount(package)),
      "Missing or previously consumed validated case input.");
  auto const config = ReadRunConfig(source, session);
  ValidateRun(source, config.physics, session,
              config.user_mode && !config.diagnostics.timing &&
                  amrex::ParallelDescriptor::IOProcessor());
  RunPlan plan(source, config);
  // Prepare the same geometry and probe ownership before allocating AA fields.
  // The mask outlives both the observer and the optional Surfel adapter.
  PreparedDiagnostics prepared;
  auto surface = PrepareSurface(
      directory, package, plan.layouts, plan.geometries,
      (config.diagnostics.needs_mask || plan.sampling.enabled) ? &prepared.mask
                                                               : nullptr,
      plan.surface_options, config.resources);
  bool const sampling =
      config.diagnostics.NeedsPointPlan() || plan.sampling.enabled;
  auto const sampling_start = sampling ? config.resources.Start() : 0.;
  {
    // Both planners consume the same partition before AA allocation.
    std::vector<PointLevel> grid;
    if (sampling) {
      grid.reserve(plan.layouts.size());
      for (std::size_t i = 0; i < plan.layouts.size(); ++i) {
        auto const& layout = plan.layouts[i];
        grid.push_back({plan.geometries[i], layout.boxes, layout.mapping});
      }
    }
    prepared.Prepare(config.diagnostics, grid, &plan.window,
                     config.checkpoint.interval);
    auto sampling_run = plan.sampling;
    if (surface && config.diagnostics.series_interval > 0 &&
        !plan.surface_options.density_path.empty())
      sampling_run.native = &surface->NativeSampling();
    AttachSurfaces(prepared, directory, package, grid, plan.checkpoint,
                   sampling_run);
  }
  if (sampling)
    config.resources.Report("sampling_plan", sampling_start);
  CheckLayoutCapacity(plan, config.diagnostics.volume,
                      prepared.sampling_capacity,
                      prepared.probes.location_bytes,
                      config.check_only || config.resources.Enabled());
  plan.checkpoint.ValidateExtensions();
  if (config.diagnostics.planar_profile_interval > 0) {
    auto const force = package.uniform_body_force;
    prepared.observers.push_back(
        MakePlanarProfile(config.diagnostics.planar_profile_interval,
                          {force.x, force.y, force.z}));
  }
#if LBM_ENABLE_TEST_HOOKS
  test::RegisterObservers(prepared.observers, package,
                          config.diagnostics.timing);
#endif
  if (config.diagnostics.wall_interval > 0 && plan.physics.planar_wall)
    prepared.observers.push_back(MakePlanarWallObserver(
        config.diagnostics.wall_interval, plan.physics.planar_wall->layer,
        config.physics.parameters.nu));
  if (!plan.summary.empty())
    session.Report(plan.summary);
  if (config.check_only) {
    session.Report("# CONFIG_OK solve");
    return;
  }
  RunSession run(config, plan, prepared, std::move(surface));
  session.Finish(
      run.Execute(plan, directory, package, config.physics.parameters));
}
} // namespace lbm3d
