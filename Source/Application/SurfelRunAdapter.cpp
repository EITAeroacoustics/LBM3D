#include "SurfelRunAdapter.H"
#include "OutputMask.H"
#include "ModelOptions.H"
#include "RunDiagnostics.H"
#include <ResourceLog.H>
#include <AMReX_ParmParse.H>
#include <stdexcept>
#include "ScientificOutput.H"

#include "SurfelSurfaceDensity.H"

#include <CasePackage.H>
#include <CompositeFluidVolumeCorrection.H>
#include <GridLayout.H>
#include <LBM3D.H>
#include <PhysicalPopulations.H>
#include <ReflectedTransportCorrection.H>
#include <EbPackage.H>
#include <SurfelPackage.H>
#include <SurfelData.H>

#include <AMReX.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <utility>

namespace lbm3d {
namespace {

// Collective across ranks; report body force from one complete coarse step.
void ReduceAndPrintIbmLoad(int step, double time_step,
                           std::array<double, 3> const& local_force,
                           std::array<double, 3> const& local_torque) {
  double loads[6]{local_force[0],  local_force[1],  local_force[2],
                  local_torque[0], local_torque[1], local_torque[2]};
  amrex::ParallelDescriptor::ReduceRealSum(loads, 6);
  for (double& load : loads) {
    load /= time_step;
  }
  amrex::Print() << std::setprecision(17) << "LBM_IBM_LOAD step=" << step
                 << " force=" << loads[0] << ',' << loads[1] << ',' << loads[2]
                 << " torque=" << loads[3] << ',' << loads[4] << ',' << loads[5]
                 << '\n';
}

} // namespace

SurfaceOptions ReadSurfaceOptions(LoadedCasePackage const& package, WallModel,
                                  DiagnosticsConfig const& diagnostics,
                                  bool user_mode, bool check_only) {
  amrex::ParmParse ibm_params("ibm");
  constexpr bool feedback = false;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      diagnostics.surface_path.empty() ||
          (package.has_surfels && LevelCount(package) > 1),
      "Surface density requires a refined Surfel case package.");
  int load_interval = 0;
  if (ibm_params.query("load_interval", load_interval)) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        (package.has_surfels || (!user_mode && load_interval == 0)) &&
            load_interval >= 0,
        "loads.interval_steps requires a fixed STL package and a nonnegative "
        "interval.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !diagnostics.timing || !load_interval ||
            load_interval > DiagnosticsConfig::timing_end_step,
        "Pure-step timing requires ibm.load_interval=0 or greater than " +
            std::to_string(DiagnosticsConfig::timing_end_step) + ".");
  }

  SurfaceOptions options{feedback, check_only, diagnostics.HasProbes(),
                         load_interval, diagnostics.surface_path};
  // Test-only native parameter. Never enable window kernels in a pure
  // advance measurement, including a run with body loads switched off.
  if (ibm_params.contains("limit_window")) {
#if LBM_ENABLE_TEST_HOOKS
    ibm_params.get("limit_window", options.limit_window);
    if (options.limit_window <= 0 || !feedback || diagnostics.timing)
      throw std::runtime_error(
          "ibm.limit_window requires a positive coarse interval, "
          "eb_spalding and timing disabled.");
#else
    throw std::runtime_error(
        "ibm.limit_window requires LBM_ENABLE_TEST_HOOKS.");
#endif
  }
  return options;
}

std::unique_ptr<SurfelRunAdapter>
PrepareSurface(std::string const& directory, LoadedCasePackage const& package,
               std::vector<GridLayout> const& layouts,
               std::vector<amrex::Geometry> const& geometries, OutputMask* mask,
               SurfaceOptions const& options,
               input::ResourceLog const& resources) {
  if (!package.has_surfels)
    return {};
  auto const start = resources.Start();
  auto surface = std::make_unique<SurfelRunAdapter>(directory, package, layouts,
                                                    geometries, mask, options);
  if (!options.check_only)
    resources.Report("surface_read", start);
  return surface;
}

SurfelRunAdapter::SurfelRunAdapter(
    std::string directory, LoadedCasePackage const& package,
    std::vector<GridLayout> const& layouts,
    std::vector<amrex::Geometry> const& geometries, OutputMask* mask,
    SurfaceOptions const& options)
    : m_directory(std::move(directory)), m_package(package),
      m_surface_density_path(options.density_path), m_mask(mask),
      m_load_interval(options.load_interval) {
#if LBM_ENABLE_TEST_HOOKS
  m_window = options.limit_window;
#endif
  if (options.check_only && !options.check_points && !options.feedback)
    return;
  int const finest_level = static_cast<int>(layouts.size()) - 1;
  m_fluid_boxes_by_level.reserve(layouts.size());
  for (int level = 0; level <= finest_level; ++level) {
    if (options.check_only && !options.check_points)
      break;
    m_fluid_boxes_by_level.push_back(ReadRefinedFluidBoxes(
        m_directory, package, level, layouts[level].mapping));
    if (mask)
      mask->AddLevel(level, geometries[level], layouts[level].boxes,
                     m_fluid_boxes_by_level.back());
  }
  if (options.check_only && !options.feedback)
    return;
  auto local_transport =
      ReadEbBlocks(m_directory, package, layouts.back().mapping);
  if (options.feedback)
    for (auto const& block : local_transport)
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          block.wall_sampling && block.wall_guard,
          "wall.model=eb_spalding requires surface.eb_wall_sampling=1 "
          "and surface.eb_wall_guard=1.");
  if (options.check_only)
    return;
  m_reflected = std::make_unique<ibm::ReflectedTransportCorrection>(
      std::move(local_transport), m_fluid_boxes_by_level.back(),
      layouts.back().boxes, layouts.back().mapping, geometries.back(),
      m_load_interval == 1, options.feedback ? package.eb_subdivisions : 0);
  auto const center = m_reflected->MomentCenter();
  amrex::Print() << std::setprecision(17)
                 << "LBM_IBM_MOMENT_CENTER x=" << center[0]
                 << " y=" << center[1] << " z=" << center[2] << '\n';
  m_base_volume = geometries.front().Domain().numPts();
  for (int axis = 0; axis < 3; ++axis) {
    m_base_volume *= geometries.front().CellSize(axis);
  }
}

SurfelRunAdapter::~SurfelRunAdapter() = default;

PopulationStepCorrection* SurfelRunAdapter::Correction() const {
  return m_reflected.get();
}

void SurfelRunAdapter::Initialize(std::vector<LBM3D const*> const& levels) {
  if (!m_reflected) {
    return;
  }
  m_reflected->Initialize(levels.back()->DistributionState());
  if (m_load_interval > 0 && !m_package.bodies.empty())
    m_reflected->PlanBodyLoads(m_package.bodies);
#if LBM_ENABLE_TEST_HOOKS
  if (m_window) {
    m_first_coarse = levels.front()->Step();
    m_first_fine = levels.back()->Step();
    m_reflected->BeginWallWindow(m_first_fine);
    amrex::Print() << "LBM_IBM_WINDOW_START coarse=" << m_first_coarse
                   << " fine=" << m_first_fine << " width=" << m_window
                   << " loads=" << m_load_interval << '\n';
  }
#endif
  if (m_load_interval > 0)
    m_reflected->SetCollectLoads(levels.front()->Step() % m_load_interval ==
                                 m_load_interval - 1);
  std::vector<DistributionFab const*> distributions;
  std::vector<amrex::Real> cell_volumes;
  distributions.reserve(levels.size());
  cell_volumes.reserve(levels.size());
  for (LBM3D const* solver : levels) {
    distributions.push_back(&solver->DistributionState());
    auto const cell_size = solver->DomainGeometry().CellSizeArray();
    cell_volumes.push_back(cell_size[0] * cell_size[1] * cell_size[2]);
  }
  m_fluid_correction = std::make_unique<ibm::CompositeFluidVolumeCorrection>(
      std::move(m_fluid_boxes_by_level), std::move(distributions),
      std::move(cell_volumes));
}

double SurfelRunAdapter::FluidMass(std::vector<LBM3D const*> const& levels,
                                   double composite_mass) {
  // Reuse the cut-cell correction when metrics, balance and final output
  // coincide.
  if (m_mass_step != levels.front()->Step()) {
    std::vector<PhysicalPopulationReader> readers;
    readers.reserve(levels.size());
    for (LBM3D const* solver : levels) {
      readers.push_back(solver->MakePhysicalPopulationReader());
    }
    m_missing_mass = m_fluid_correction->MissingFluidMass(readers);
    m_mass_step = levels.front()->Step();
  }
  return composite_mass - m_missing_mass;
}

void SurfelRunAdapter::PrintFluidMass(char const* label,
                                      std::vector<LBM3D const*> const& levels,
                                      double composite_mass) {
  double const fluid_mass = FluidMass(levels, composite_mass);
  double const missing_volume = m_fluid_correction->MissingFluidVolume();
  amrex::Print() << std::setprecision(17) << label
                 << " step=" << levels.front()->Step()
                 << " fluid_volume=" << m_base_volume - missing_volume
                 << " fluid_mass=" << fluid_mass << '\n';
}

#if LBM_ENABLE_TEST_HOOKS
// Publish absolute (start,end] intervals. The first fine step consumes the
// state at start. Restart can bisect a window, but never changes its phase.
void SurfelRunAdapter::FlushWindow(int coarse, int fine) {
  if (coarse == m_first_coarse)
    return;
  namespace mpi = amrex::ParallelDescriptor;
  using amrex::Long;
  auto const totals = m_reflected->TakeWallWindow();
  Long counts[4], times[4];
  double sums[4], minimum[2];
  for (int i = 0; i < 2; ++i) {
    auto const& phase = totals[i];
    counts[2 * i] = phase.groups;
    counts[2 * i + 1] = phase.limited;
    sums[2 * i] = phase.requested;
    sums[2 * i + 1] = phase.withheld;
    minimum[i] = phase.minimum;
    times[i] = phase.first_limited ? phase.first_limited
                                   : std::numeric_limits<Long>::max();
    // Every rank, even one with zero root groups, must have observed
    // exactly the old-step parities implied by the hierarchy clock.
    Long const expected =
        (Long(fine) + 1 - i) / 2 - (Long(m_first_fine) + 1 - i) / 2;
    AMREX_ALWAYS_ASSERT(phase.steps == expected && expected > 0);
  }
  // Check both endpoints across ranks without summing the shared clock.
  times[2] = m_first_fine;
  times[3] = fine;
  Long last[2]{m_first_fine, fine};
  mpi::ReduceLongMin(times, 4);
  mpi::ReduceLongMax(last, 2);
  AMREX_ALWAYS_ASSERT(times[2] == last[0] && times[3] == last[1]);
  mpi::ReduceLongSum(counts, 4);
  mpi::ReduceRealSum(sums, 4);
  mpi::ReduceRealMin(minimum, 2);
  for (int i = 0; i < 2; ++i) {
    auto const groups = counts[2 * i], limited = counts[2 * i + 1];
    double const requested = sums[2 * i], withheld = sums[2 * i + 1];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        groups > 0 && limited >= 0 && limited <= groups && minimum[i] > 0. &&
            minimum[i] <= 1. && std::isfinite(requested) && withheld >= 0. &&
            withheld <= requested,
        "Invalid EB2 wall window: check final factors and available mass.");
    amrex::Print() << std::setprecision(17)
                   << "LBM_IBM_WINDOW begin=" << m_first_coarse
                   << " end=" << coarse << " fine_begin=" << m_first_fine
                   << " fine_end=" << fine << " parity=" << i
                   << " steps=" << totals[i].steps << " groups=" << groups
                   << " limited=" << limited
                   << " first=" << (limited ? times[i] : 0)
                   << " minimum=" << minimum[i] << " requested_l1=" << requested
                   << " withheld_l1=" << withheld << '\n';
  }
  m_first_coarse = coarse;
  m_first_fine = fine;
}
#endif

void SurfelRunAdapter::AfterStep(std::vector<LBM3D const*> const& levels,
                                 std::optional<double> composite_mass) {
  if (!m_reflected) {
    return;
  }
  int const step = levels.front()->Step();
#if LBM_ENABLE_TEST_HOOKS
  if (m_window && step % m_window == 0)
    FlushWindow(step, levels.back()->Step());
#endif
  if (composite_mass) {
    PrintFluidMass("LBM_IBM_FLUID_MASS", levels, *composite_mass);
  }
  if (m_load_interval > 0) {
    if (step % m_load_interval == 0) {
      if (m_reflected->HasWallSampling()) {
        auto const target = m_reflected->LocalWallTarget();
        auto const limits = m_reflected->LocalWallLimits();
        double report[]{target[0], target[1], target[2], target[3],
                        limits[0], limits[1], limits[2], limits[3]};
        amrex::ParallelDescriptor::ReduceRealSum(report, 8);
        amrex::Print() << std::setprecision(17)
                       << "LBM_IBM_WALL_TARGET step=" << step
                       << " fine_step=" << levels.back()->Step()
                       << " lattice_impulse=" << report[0] << "," << report[1]
                       << "," << report[2] << " stress_sum=" << report[3]
                       << "\n";
        if (report[4] > 0.)
          amrex::Print() << std::setprecision(17)
                         << "LBM_IBM_WALL_LIMIT step=" << step
                         << " fine_step=" << levels.back()->Step()
                         << " groups=" << static_cast<amrex::Long>(report[4])
                         << " limited=" << static_cast<amrex::Long>(report[5])
                         << " requested_l1=" << report[6]
                         << " withheld_l1=" << report[7] << "\n";
      }
      // All body torques and the independent total use LBM_IBM_MOMENT_CENTER.
      auto loads = m_reflected->LocalBodyLoads();
      if (!loads.empty()) {
        amrex::ParallelDescriptor::ReduceRealSum(
            loads.data(), static_cast<int>(loads.size()));
        for (double& value : loads) {
          value /= levels.front()->TimeStep();
          if (!std::isfinite(value))
            throw std::runtime_error("Nonfinite named IBM load");
        }
        for (std::size_t b = 0; b < m_package.bodies.size(); ++b) {
          auto const* f = loads.data() + 6 * b;
          amrex::Print() << std::setprecision(17)
                         << "LBM_IBM_BODY_LOAD step=" << step
                         << " body=" << m_package.bodies[b].name
                         << " force=" << f[0] << ',' << f[1] << ',' << f[2]
                         << " torque=" << f[3] << ',' << f[4] << ',' << f[5]
                         << '\n';
        }
      }
      ReduceAndPrintIbmLoad(step, levels.front()->TimeStep(),
                            m_reflected->AccumulatedLocalBodyImpulse(),
                            m_reflected->AccumulatedLocalBodyTorqueImpulse());
    }
    m_reflected->ResetAccumulatedLoad();
    m_reflected->SetCollectLoads(step % m_load_interval == m_load_interval - 1);
  }
}

void SurfelRunAdapter::WriteFrame(LBM3D const& finest, int first_step) {
  if (IsScientificOutput(m_surface_density_path)) {
    WriteSurfelSurfaceDensity(finest, m_package, m_directory, *m_mask,
                              m_surface, m_surface_density_path, first_step);
    m_surface_series = true;
  }
}

void SurfelRunAdapter::Finish(std::vector<LBM3D const*> const& levels,
                              double final_composite_mass) {
#if LBM_ENABLE_TEST_HOOKS
  if (m_window)
    FlushWindow(levels.front()->Step(), levels.back()->Step());
#endif
  if (m_surface_series)
    PublishSeries(m_surface_density_path);
  else if (!m_surface_density_path.empty()) {
    WriteSurfelSurfaceDensity(*levels.back(), m_package, m_directory, *m_mask,
                              m_surface, m_surface_density_path);
  }
  if (m_reflected) {
    PrintFluidMass("LBM_IBM_MASS", levels, final_composite_mass);
  }
}

} // namespace lbm3d
