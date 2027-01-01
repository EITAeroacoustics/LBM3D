#include <SampleStorage.H>
#include <FixedLevelClock.H>
#include "SurfelRunAdapter.H"
#include "OutputMask.H"
#include "RunDiagnostics.H"
#include <ResourceLog.H>
#include <AMReX_BLProfiler.H>
#include <AMReX_ParmParse.H>
#include <stdexcept>
#include "ScientificOutput.H"

#include "SurfelSurfaceDensity.H"

#include <CasePackage.H>
#include <CollectiveCallback.H>
#include <CompositeFluidVolumeCorrection.H>
#include <GridLayout.H>
#include <LBM3D.H>
#include <PhysicalPopulations.H>
#include <ReflectedTransportCorrection.H>
#include <CurvedWall.H>
#include <EbPackage.H>
#include <RecordView.H>
#include <SurfelPackagePrivate.H>
#include <SurfelData.H>

#include <AMReX.H>
#include <AMReX_Geometry.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <span>
#include <utility>

namespace lbm3d {
namespace {

void PrintIbmLoad(int step, double const* loads) {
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

  return {check_only, diagnostics.NeedsPointPlan(), load_interval,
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
  if (options.check_only)
    return {};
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
      m_load_interval(options.load_interval), m_wall(options.wall.has_value()),
      m_wall_interval(options.wall_interval), m_wall_path(options.wall_path) {
  BL_PROFILE("LBM.SurfaceSetup");
  if (options.check_only && !options.check_points && !m_wall)
    return;
  int const finest_level = static_cast<int>(layouts.size()) - 1;
  if (!options.check_only)
    m_fluid_boxes_by_level.reserve(layouts.size());
  std::vector<case_io::EbBlock> local_transport;
  for (int level = 0; level <= finest_level; ++level) {
    // Before FAB allocation the finest partition serves both archives.
    case_io::RecordLayout const layout(layouts[level].mapping);
    auto records =
        case_io::ReadRefinedFluidBoxes(m_directory, package, level, layout);
    if (mask) {
      BL_PROFILE("LBM.BuildSurfaceMask");
      mask->AddLevel(level, geometries[level], layouts[level].boxes, records);
    }
    // Curved-wall preflight also needs the finest EB2 stencil.
    if (options.check_only && !(m_wall && level == finest_level))
      continue;
    m_fluid_boxes_by_level.push_back(std::move(records));
    if (level == finest_level)
      local_transport = case_io::ReadEbBlocks(m_directory, package, layout);
  }
  if (options.check_only && !m_wall)
    return;
  std::unique_ptr<ibm::detail::CurvedWall> wall;
  if (m_wall) {
    auto const& g = geometries.back();
    wall = std::make_unique<ibm::detail::CurvedWall>(
        local_transport, m_fluid_boxes_by_level.back(), g);
    wall->SelectOuter(local_transport, m_fluid_boxes_by_level.back(),
                      layouts.back().boxes, layouts.back().mapping,
                      g.CellSize(0), *options.wall);
    // Preflight needs stencil and connectivity checks, but writes no frames.
    if (options.check_only)
      return;
    if (!m_wall_path.empty())
      for (auto const& b : local_transport)
        for (auto const& p : b.boundaries) {
          auto center = p.centroid;
          for (int i = 0; i < 3; ++i)
            center[i] += g.LoEdge(p.cell[i] - g.Domain().smallEnd(i), i);
          m_wall_centers.emplace(p.cell, center);
        }
  }
  m_reflected = std::make_unique<ibm::ReflectedTransportCorrection>(
      std::move(local_transport), m_fluid_boxes_by_level.back(),
      layouts.back().boxes, layouts.back().mapping, geometries.back(),
      // Reserve load storage before binding the first (possibly restarted)
      // step.
      m_load_interval > 0 && m_package.bodies.size() <= 1, std::move(wall));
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

std::size_t SurfelRunAdapter::FluidPlanBytes(bool retained) const {
  return m_fluid_correction ? m_fluid_correction->CellPlanBytes(retained) : 0;
}

void SurfelRunAdapter::Initialize(std::vector<LBM3D const*> const& levels) {
  if (!m_reflected) {
    return;
  }
  m_reflected->Initialize(levels.back()->DistributionState());
  PlanWallSample(levels);
  if (m_load_interval > 0 && !m_package.bodies.empty()) {
    // An uncovered source is local. Agree before reducing the fluid volume.
    detail::CollectiveCallback(amrex::ParallelDescriptor::Communicator(),
                               "IBM body loads", levels.front()->Step(), [&] {
                                 m_reflected->PlanBodyLoads(m_package.bodies);
                               });
  }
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
  if (m_wall_interval && step % m_wall_interval == 0)
    WriteWallSample(levels);
  PlanWallSample(levels);
  if (composite_mass) {
    PrintFluidMass("LBM_IBM_FLUID_MASS", levels, *composite_mass);
  }
  if (m_load_interval > 0) {
    if (step % m_load_interval == 0) {
      // A sole body uses the total's source order and moment center. For
      // multiple bodies append the independently accumulated total.
      auto const& named = m_reflected->LocalBodyLoads();
      auto const force = m_reflected->AccumulatedLocalBodyImpulse();
      auto const torque = m_reflected->AccumulatedLocalBodyTorqueImpulse();
      std::array<double, 6> total{force[0],  force[1],  force[2],
                                  torque[0], torque[1], torque[2]};
      std::span<double> loads(total);
      std::vector<double> packed;
      if (named.size() > total.size()) {
        if (named.size() > std::numeric_limits<int>::max() - total.size())
          throw std::overflow_error("Too many IBM loads for MPI reduction");
        packed.reserve(named.size() + total.size());
        packed.insert(packed.end(), named.begin(), named.end());
        packed.insert(packed.end(), total.begin(), total.end());
        loads = packed;
      }
      amrex::ParallelDescriptor::ReduceRealSum(loads.data(),
                                               static_cast<int>(loads.size()));
      for (double& value : loads)
        value /= levels.front()->TimeStep();
      for (double value : loads.first(named.size()))
        if (!std::isfinite(value))
          throw std::runtime_error("Nonfinite named IBM load");
      for (std::size_t b = 0; b < m_package.bodies.size(); ++b) {
        auto const* f = loads.data() + 6 * b;
        amrex::Print() << std::setprecision(17)
                       << "LBM_IBM_BODY_LOAD step=" << step
                       << " body=" << m_package.bodies[b].name
                       << " force=" << f[0] << ',' << f[1] << ',' << f[2]
                       << " torque=" << f[3] << ',' << f[4] << ',' << f[5]
                       << '\n';
      }
      PrintIbmLoad(step, loads.last<6>().data());
      m_reflected->ResetAccumulatedLoad();
    }
    m_reflected->SetCollectLoads(step % m_load_interval == m_load_interval - 1);
  }
}

void SurfelRunAdapter::PlanWallSample(std::vector<LBM3D const*> const& levels) {
  if (m_wall_interval > 0 &&
      levels.front()->Step() % m_wall_interval == m_wall_interval - 1)
    m_reflected->ObserveWallIn(
        detail::Substeps(static_cast<int>(levels.size()) - 1));
}

void SurfelRunAdapter::WriteFrame(LBM3D const& finest, int first_step,
                                  CentroidBudget* budget) {
  if (!m_surface_density_path.empty()) {
    bool const first = !m_surface;
    WriteSurfelSurfaceDensity(finest, m_package, m_directory, *m_mask,
                              m_surface, m_surface_density_path, first_step,
                              budget, m_sampling);
    if (first) {
      m_surface->frame.AddStorage(m_frame_storage, *m_sampling);
      if (m_report_storage)
        m_frame_storage.Report("surface");
    }
  }
}

void SurfelRunAdapter::Finish(std::vector<LBM3D const*> const& levels,
                              double final_composite_mass) {
  if (m_first_wall >= 0)
    PublishSeries(m_wall_path);
  // Only a time series has created a surface plan before Finish.
  if (m_surface)
    PublishSeries(m_surface_density_path);
  else
    WriteFrame(*levels.back(), -1);
  m_surface.reset();
  m_sampling.reset();
  if (m_reflected) {
    PrintFluidMass("LBM_IBM_MASS", levels, final_composite_mass);
  }
}

} // namespace lbm3d
