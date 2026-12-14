#include "SurfelRunAdapter.H"
#include "OutputMask.H"
#include "SolverInput.H"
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
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <array>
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

SurfelRunAdapter::SurfelRunAdapter(
    std::string directory, LoadedCasePackage const& package,
    std::vector<GridLayout> const& layouts,
    std::vector<amrex::Geometry> const& geometries, OutputMask* mask)
    : m_directory(std::move(directory)), m_package(package),
      m_surface_density_path(ReadSurfelSurfaceDensityPath()), m_mask(mask) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_surface_density_path.empty() || package.has_surfels,
      "lbm3d.surfel_density_path requires a Surfel case package.");
  if (!package.has_surfels) {
    return;
  }
  amrex::ParmParse("ibm").query("load_interval", m_load_interval);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_load_interval >= 0,
                                   "ibm.load_interval must be nonnegative.");
  int const finest_level = static_cast<int>(layouts.size()) - 1;
  m_fluid_boxes_by_level.reserve(layouts.size());
  for (int level = 0; level <= finest_level; ++level) {
    m_fluid_boxes_by_level.push_back(ReadRefinedFluidBoxes(
        m_directory, package, level, layouts[level].mapping));
    if (mask)
      mask->AddLevel(level, geometries[level], layouts[level].boxes,
                     m_fluid_boxes_by_level.back());
  }
  auto local_transport =
      ReadEbBlocks(m_directory, package, layouts.back().mapping);
  m_reflected = std::make_unique<ibm::ReflectedTransportCorrection>(
      std::move(local_transport), m_fluid_boxes_by_level.back(),
      layouts.back().boxes, layouts.back().mapping, geometries.back(),
      m_load_interval == 1, EbSpaldingEnabled() ? package.eb_subdivisions : 0);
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

void SurfelRunAdapter::ValidateTimingRun(bool timing,
                                         int timing_end_step) const {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !timing || m_load_interval == 0 || m_load_interval > timing_end_step,
      "Pure-step timing requires ibm.load_interval=0 or greater than " +
          std::to_string(timing_end_step) + ".");
}

void SurfelRunAdapter::Initialize(std::vector<LBM3D const*> const& levels) {
  if (!m_reflected) {
    return;
  }
  m_reflected->Initialize(levels.back()->DistributionState());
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

void SurfelRunAdapter::PrintFluidMass(char const* label,
                                      std::vector<LBM3D const*> const& levels,
                                      double composite_mass) {
  std::vector<PhysicalPopulationReader> readers;
  readers.reserve(levels.size());
  for (LBM3D const* solver : levels) {
    readers.push_back(solver->MakePhysicalPopulationReader());
  }
  double const missing_mass = m_fluid_correction->MissingFluidMass(readers);
  double const missing_volume = m_fluid_correction->MissingFluidVolume();
  amrex::Print() << std::setprecision(17) << label
                 << " step=" << levels.front()->Step()
                 << " fluid_volume=" << m_base_volume - missing_volume
                 << " fluid_mass=" << composite_mass - missing_mass << '\n';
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
