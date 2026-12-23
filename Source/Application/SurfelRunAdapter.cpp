#include <SampleStorage.H>
#include "SurfelRunAdapter.H"
#include "OutputMask.H"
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

SurfaceOptions ReadSurfaceOptions(LoadedCasePackage const& package,
                                  DiagnosticsConfig const& diagnostics,
                                  bool user_mode, bool check_only) {
  amrex::ParmParse ibm_params("ibm");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      diagnostics.surface_path.empty() ||
          (package.has_surfels && LevelCount(package) > 1),
      "Surface density requires a refined Surfel case package.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      diagnostics.surface_path.empty() || package.has_native_support,
      "Surface density requires a precomputed SurfaceSupportV2 archive.");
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

  return {check_only, diagnostics.HasProbes(), load_interval,
          diagnostics.surface_path, diagnostics.report_storage};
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
      m_report_storage(options.report_storage),
      m_load_interval(options.load_interval) {
  if (options.check_only && !options.check_points)
    return;
  int const finest_level = static_cast<int>(layouts.size()) - 1;
  m_fluid_boxes_by_level.reserve(layouts.size());
  for (int level = 0; level <= finest_level; ++level) {
    m_fluid_boxes_by_level.push_back(ReadRefinedFluidBoxes(
        m_directory, package, level, layouts[level].mapping));
    if (mask)
      mask->AddLevel(level, geometries[level], layouts[level].boxes,
                     m_fluid_boxes_by_level.back());
  }
  if (options.check_only)
    return;
  auto local_transport =
      ReadEbBlocks(m_directory, package, layouts.back().mapping);
  m_reflected = std::make_unique<ibm::ReflectedTransportCorrection>(
      std::move(local_transport), m_fluid_boxes_by_level.back(),
      layouts.back().boxes, layouts.back().mapping, geometries.back(),
      // Reserve load storage before binding the first (possibly restarted)
      // step.
      m_load_interval > 0);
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

ibm::ReflectedTransportCorrection* SurfelRunAdapter::Correction() const {
  return m_reflected.get();
}

void SurfelRunAdapter::Initialize(std::vector<LBM3D const*> const& levels) {
  if (!m_reflected) {
    return;
  }
  m_reflected->Initialize(levels.back()->DistributionState());
  if (m_load_interval > 0 && !m_package.bodies.empty())
    m_reflected->PlanBodyLoads(m_package.bodies);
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

void SurfelRunAdapter::AfterStep(std::vector<LBM3D const*> const& levels,
                                 std::optional<double> composite_mass) {
  if (!m_reflected) {
    return;
  }
  int const step = levels.front()->Step();
  if (composite_mass) {
    PrintFluidMass("LBM_IBM_FLUID_MASS", levels, *composite_mass);
  }
  if (m_load_interval > 0) {
    if (step % m_load_interval == 0) {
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

void SurfelRunAdapter::WriteFrame(LBM3D const& finest, int first_step,
                                  CentroidBudget* budget) {
  if (!m_surface_density_path.empty()) {
    bool const report = m_report_storage && !m_surface;
    WriteSurfelSurfaceDensity(finest, m_package, m_directory, *m_mask,
                              m_surface, m_surface_density_path, first_step,
                              budget);
    if (report) {
      SampleStorage bytes;
      m_surface->frame.AddStorage(bytes, m_surface->sampling);
      bytes.host += m_surface->encoding.CapacityBytes();
      bytes.Report("surface");
    }
  }
}

void SurfelRunAdapter::Finish(std::vector<LBM3D const*> const& levels,
                              double final_composite_mass) {
  // Only a time series has created a surface plan before Finish.
  if (m_surface)
    PublishSeries(m_surface_density_path);
  else
    WriteFrame(*levels.back(), -1);
  m_surface.reset();
  if (m_reflected) {
    PrintFluidMass("LBM_IBM_MASS", levels, final_composite_mass);
  }
}

} // namespace lbm3d
