#include <CasePackage.H>
#include <EbPackage.H>
#include <SurfelPackage.H>
#include <PhysicalPopulations.H>
#include <CompositeMetrics.H>
#include <FixedHierarchyDriver.H>
#include <LBM3D.H>
#include <InitialStateWriter.H>
#include <HierarchyStepProbe.H>
#include <CompositeFluidVolumeCorrection.H>
#include <D3Q19.H>
#include <PopulationStepCorrection.H>
#include <ReflectedTransportCorrection.H>
#include <SurfelData.H>
#include <Collision.H>
#include <PackageInitialState.H>

#include "../Core/RefinementFieldStream.H"
#include <CurvedWall.H>
#include "WallStateProbe.H"
#include "PlateProbe.H"
#include "RingImpulseProbe.H"
#include "IncidentContract.H"
#if LBM_ENABLE_TEST_HOOKS
#include <GridQuery.H>
#include <PhysicalStateDiagnosticsPlan.H>
#endif

#include <AMReX.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <mpi.h>
#include <unistd.h>
#include <iomanip>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using Four = std::array<double, 4>;

#if LBM_ENABLE_TEST_HOOKS
bool peak_history = false;
amrex::BoxArray const* peak_children = nullptr;

// Single-rank test. The solver locates maxima only above its Mach gate.
// Recompute the squared speed, since squaring a rounded Mach number
// cannot reproduce the exact comparison in LocateMachPeak.
void ObservePeak(lbm3d::LBM3D const& solver, double mach, int level) {
  auto const& f = solver.DistributionState();
  auto const arrays = f.const_arrays();
  auto const physical = solver.MakePhysicalPopulationReader();
  auto const u2 = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpMax>{}, amrex::TypeList<amrex::Real>{}, f,
      amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Real> {
        auto const m = physical.ReadMoments(arrays[box], box, i, j, k);
        return {m.ux * m.ux + m.uy * m.uy + m.uz * m.uz};
      });
  AMREX_ALWAYS_ASSERT(std::abs(std::sqrt(3. * u2) - mach) < 1.e-12);
  lbm3d::LBM3D const* levels[] = {&solver};
  auto const peak = lbm3d::detail::LocateMachPeak(levels, {}, 0, u2);
  auto const c = peak.cell;
  lbm3d::grid::Hits hits;
  amrex::IntVect const iv(c);
  lbm3d::grid::Intersections(f.boxArray(), amrex::Box(iv, iv), hits);
  AMREX_ALWAYS_ASSERT(hits.size() == 1);
  int const local = f.localindex(hits.front().first);
  AMREX_ALWAYS_ASSERT(local >= 0);
  amrex::Gpu::DeviceVector<lbm3d::Moments> values(1);
  auto* out = values.data();
  amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE(int) noexcept {
    *out = physical.ReadMoments(arrays[local], local, c[0], c[1], c[2]);
  });
  lbm3d::Moments m{};
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, values.begin(), values.end(), &m);
  if (level == 2) {
    auto const child = amrex::refine(amrex::Box(iv, iv), 2);
    lbm3d::grid::Hits overlap;
    lbm3d::grid::Intersections(*peak_children, child, overlap);
    int count = 0;
    for (auto const& part : overlap)
      count += int(part.second.numPts());
    AMREX_ALWAYS_ASSERT(count >= 0 && count <= 8);
    amrex::Print() << "PARENT_COVER step=" << solver.Step()
                   << " children=" << count << '\n';
  }
  amrex::Print() << std::setprecision(17)
                 << (level == 2 ? "PARENT_PEAK step=" : "WALL_PEAK step=")
                 << solver.Step() << " cell=" << c[0] << ',' << c[1] << ','
                 << c[2] << " rho=" << m.rho << " velocity=" << m.ux << ','
                 << m.uy << ',' << m.uz << '\n';
}
#endif

void InspectLevel(int level, lbm3d::LBM3D const& solver) {
#if LBM_ENABLE_TEST_HOOKS
  if (level == 3 && lbm3d::test::reflected_load_probe && solver.Step() <= 1)
    lbm3d::test::PlateColumn(solver);
  if (level == 3 && lbm3d::test::inclined_probe && solver.Step() <= 3)
    lbm3d::test::InclinedColumn(solver);
  if (level == 3 && lbm3d::test::plate_state && solver.Step() > 0)
    lbm3d::test::plate_state->SampleStep(solver, solver.Step());
#endif
  auto const state = lbm3d::ReducePhysicalStateMetrics(solver);
#if LBM_ENABLE_TEST_HOOKS
  if (((peak_history && level == 3) || (peak_children && level == 2)) &&
      state.Valid())
    ObservePeak(solver, state.max_ma, level);
#endif
  auto const& cell = state.peak.cell;
  amrex::Print() << std::setprecision(17) << "WALL_STATE level=" << level
                 << " step=" << solver.Step() << " cells=" << state.valid_cells
                 << " min_rho=" << state.min_rho << " min_f=" << state.min_f
                 << " max_ma=" << state.max_ma
                 << " over_limit=" << (state.max_ma >= lbm3d::MachPeak::limit)
                 << " cell=" << cell[0] << ',' << cell[1] << ',' << cell[2]
                 << '\n';
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(state.Valid(), "Invalid subcycle state.");
}

struct StepLedger {
  Four previous_fluid{};
  Four previous_sent{};
};

Four FluidTotals(
    lbm3d::FixedHierarchyDriver const& driver,
    lbm3d::ibm::CompositeFluidVolumeCorrection& volume_correction) {
  std::vector<lbm3d::LBM3D const*> levels;
  std::vector<lbm3d::PhysicalPopulationReader> readers;
  levels.reserve(driver.LevelCount());
  readers.reserve(driver.LevelCount());
  for (int level = 0; level < driver.LevelCount(); ++level) {
    levels.push_back(&driver.Level(level));
    readers.push_back(driver.Level(level).MakePhysicalPopulationReader());
  }
  auto const all =
      lbm3d::ComputeCompositeMoments(levels, driver.CoveredRegions());
  double const missing_mass = volume_correction.MissingFluidMass(readers);
  auto const missing_momentum = volume_correction.MissingFluidMomentum(readers);
  return {all.mass - missing_mass, all.momentum[0] - missing_momentum[0],
          all.momentum[1] - missing_momentum[1],
          all.momentum[2] - missing_momentum[2]};
}

template <typename Relaxation>
Four ComputeSentFlux(lbm3d::LBM3D const& coarse, Relaxation relaxation) {
  auto const& distribution = coarse.DistributionState();
  auto const fields = distribution.const_arrays();
  auto const reader = coarse.MakePhysicalPopulationReader();
  auto const& geometry = coarse.DomainGeometry();
  int const lo_x = geometry.Domain().smallEnd(0);
  int const hi_x = geometry.Domain().bigEnd(0);
  amrex::GpuArray<int, lbm3d::d3q19::ndir> cx{};
  amrex::GpuArray<int, lbm3d::d3q19::ndir> cy{};
  amrex::GpuArray<int, lbm3d::d3q19::ndir> cz{};
  for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
    cx[q] = lbm3d::d3q19::cx[q];
    cy[q] = lbm3d::d3q19::cy[q];
    cz[q] = lbm3d::d3q19::cz[q];
  }
  auto const reduced = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum,
                      amrex::ReduceOpSum, amrex::ReduceOpSum>{},
      amrex::TypeList<amrex::Real, amrex::Real, amrex::Real, amrex::Real>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real,
                             amrex::Real> {
        // In this ledger y and z are periodic. Full-face extrapolation
        // can replace every arriving direction, even the rest population.
        // Count escaped and arrived links once, on their source rank.
        if (i > lo_x + 1 && i < hi_x - 1) {
          return {0.0, 0.0, 0.0, 0.0};
        }
        amrex::Real post_collision[lbm3d::d3q19::ndir];
        reader.ReadPostCollisionCell<false>(fields[box], box, i, j, k,
                                            relaxation, post_collision);
        amrex::Real outgoing[4]{};
        for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
          if (i + cx[q] <= lo_x || i + cx[q] >= hi_x) {
            amrex::Real const post = post_collision[q];
            outgoing[0] += post;
            outgoing[1] += cx[q] * post;
            outgoing[2] += cy[q] * post;
            outgoing[3] += cz[q] * post;
          }
        }
        return {outgoing[0], outgoing[1], outgoing[2], outgoing[3]};
      });
  Four outgoing = {amrex::get<0>(reduced), amrex::get<1>(reduced),
                   amrex::get<2>(reduced), amrex::get<3>(reduced)};
  double cell_volume = 1.0;
  for (int axis = 0; axis < 3; ++axis) {
    cell_volume *= geometry.CellSize(axis);
  }
  for (int component = 0; component < 4; ++component) {
    outgoing[component] *= cell_volume;
    amrex::ParallelDescriptor::ReduceRealSum(outgoing[component]);
  }
  return outgoing;
}

Four SentBoundaryFlux(lbm3d::LBM3D const& coarse,
                      lbm3d::BoundaryConditions const& boundary) {
  Four flux{};
  if (boundary.lo[0] == lbm3d::BoundaryCondition::VelocityInlet) {
    coarse.MakePhysicalPopulationReader().WithRelaxation(
        coarse.RelaxationTime(),
        [&](auto relaxation) { flux = ComputeSentFlux(coarse, relaxation); });
  }
  return flux;
}

Four ReceivedBoundaryFlux(lbm3d::LBM3D const& coarse,
                          lbm3d::BoundaryConditions const& boundary) {
  if (boundary.lo[0] != lbm3d::BoundaryCondition::VelocityInlet) {
    return {};
  }
  auto const& distribution = coarse.DistributionState();
  auto const fields = distribution.const_arrays();
  auto const reader = coarse.MakePhysicalPopulationReader();
  auto const& geometry = coarse.DomainGeometry();
  int const lo_x = geometry.Domain().smallEnd(0);
  int const hi_x = geometry.Domain().bigEnd(0);
  amrex::GpuArray<int, lbm3d::d3q19::ndir> cx{};
  amrex::GpuArray<int, lbm3d::d3q19::ndir> cy{};
  amrex::GpuArray<int, lbm3d::d3q19::ndir> cz{};
  for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
    cx[q] = lbm3d::d3q19::cx[q];
    cy[q] = lbm3d::d3q19::cy[q];
    cz[q] = lbm3d::d3q19::cz[q];
  }
  auto const reduced = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum, amrex::ReduceOpSum,
                      amrex::ReduceOpSum, amrex::ReduceOpSum>{},
      amrex::TypeList<amrex::Real, amrex::Real, amrex::Real, amrex::Real>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<amrex::Real, amrex::Real, amrex::Real,
                             amrex::Real> {
        if (i != lo_x && i != hi_x) {
          return {0.0, 0.0, 0.0, 0.0};
        }
        amrex::Real incoming[4]{};
        for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {

          amrex::Real const value = reader.Read(fields[box], i, j, k, q);
          incoming[0] += value;
          incoming[1] += cx[q] * value;
          incoming[2] += cy[q] * value;
          incoming[3] += cz[q] * value;
        }
        return {incoming[0], incoming[1], incoming[2], incoming[3]};
      });
  Four incoming{amrex::get<0>(reduced), amrex::get<1>(reduced),
                amrex::get<2>(reduced), amrex::get<3>(reduced)};
  double cell_volume = 1.0;
  for (int axis = 0; axis < 3; ++axis) {
    cell_volume *= geometry.CellSize(axis);
  }
  for (double& component : incoming) {
    component *= cell_volume;
    amrex::ParallelDescriptor::ReduceRealSum(component);
  }
  return incoming;
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  int const rank = amrex::ParallelDescriptor::MyProc();
  {
    // Reject obsolete fixtures before loading a package. Silent fallback
    // would incorrectly label EB2 results as an alternative geometry.
    for (auto key : {"wall_geometry", "sdf_band", "sdf_directory",
                     "sdf_quadrature", "probe_band"})
      if (amrex::ParmParse("test").contains(key))
        amrex::Abort(std::string("EB2 only. Remove obsolete test.") + key);
    std::string directory;
    amrex::ParmParse("package").get("path", directory);
    auto const package = lbm3d::ReadCasePackage(directory);
    int const level_count = lbm3d::LevelCount(package);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        level_count >= 4 && level_count <= 6,
        "Refined Surfel contract requires four to six levels.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !package.has_surfels || package.surfel_level == level_count - 1,
        "Refined Surfel contract requires Surfels on the finest level.");

    int steps = 10;
    amrex::ParmParse("test").query("steps", steps);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(steps >= 0,
                                     "test.steps must be nonnegative.");
    bool wall_audit = false;
    amrex::ParmParse("test").query("wall_audit", wall_audit);
#if LBM_ENABLE_TEST_HOOKS
    amrex::ParmParse("test").query("peak_history", peak_history);
    bool parent_peak = false;
    amrex::ParmParse("test").query("parent_peak", parent_peak);
    AMREX_ALWAYS_ASSERT(!parent_peak || peak_history);
    if (parent_peak)
      peak_children = &lbm3d::LevelBoxes(package, 3);
    AMREX_ALWAYS_ASSERT(!peak_history ||
                        (wall_audit && level_count == 4 &&
                         amrex::ParallelDescriptor::NProcs() == 1));
    if (wall_audit)
      lbm3d::test::hierarchy_step_probe = InspectLevel;
#else
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!wall_audit,
                                     "Wall audit requires test hooks.");
#endif
    bool collect_loads = true;
    amrex::ParmParse("test").query("collect_loads", collect_loads);
    bool const ledger_supported =
        package.sponge_layout.boxes.empty() &&
        package.boundary.lo[1] == lbm3d::BoundaryCondition::Periodic &&
        package.boundary.hi[1] == lbm3d::BoundaryCondition::Periodic &&
        package.boundary.lo[2] == lbm3d::BoundaryCondition::Periodic &&
        package.boundary.hi[2] == lbm3d::BoundaryCondition::Periodic;
    amrex::Real nu = 0.1;
    amrex::ParmParse("physics").query("nu", nu);
    lbm3d::SolverParameters parameters(nu);
    parameters.max_step = steps;
    lbm3d::PhysicsParameters physics;
    amrex::ParmParse("test").query("smagorinsky_cs", physics.relaxation.cs);

    std::vector<lbm3d::CaseDefinition> definitions;
    std::vector<amrex::Geometry> geometries;
    std::vector<lbm3d::GridLayout> layouts;
    definitions.reserve(level_count);
    geometries.reserve(level_count);
    layouts.reserve(level_count);
    for (int level = 0; level < level_count; ++level) {
      auto const& boxes = lbm3d::LevelBoxes(package, level);
      lbm3d::GridLayout layout{boxes, amrex::DistributionMapping(boxes)};
      definitions.push_back(
          lbm3d::MakePackageCaseDefinition(package, directory, level, layout));
      geometries.push_back(lbm3d::LevelGeometry(package, level));
      layouts.push_back(std::move(layout));
    }

    std::unique_ptr<lbm3d::ibm::ReflectedTransportCorrection>
        reflected_correction;
    std::vector<std::vector<lbm3d::SurfelBoxData>> fluid_boxes;
    std::unique_ptr<lbm3d::test::WallStateProbe> probe;
    int ring_interval = 0;
    amrex::ParmParse("test").query("ring_interval", ring_interval);
#if LBM_ENABLE_TEST_HOOKS
    lbm3d::test::RingImpulseProbe ring_probe;
    lbm3d::test::ReturnPlan const* incident_plan = nullptr;
    lbm3d::test::ReturnTiming timing;
    bool incident_field = false;
    if (ring_interval)
      AMREX_ALWAYS_ASSERT(ring_interval > 0 && steps > 0 &&
                          steps % ring_interval == 0 && package.has_surfels &&
                          level_count == 4 && wall_audit && collect_loads);
#else
    AMREX_ALWAYS_ASSERT(!ring_interval);
#endif
    auto const trial_options = amrex::ParmParse("test");
    for (auto key :
         {"contact_return", "contact_until", "facet_scatter", "viscous_match",
          "match_reconstruction", "match_flux", "pair_mass", "project_mass",
          "tangent_normal", "patch_traction", "sample_average", "tangent_mix",
          "retain_sgs", "surface_response", "traction_terms", "matching_mean"})
      if (trial_options.contains(key))
        amrex::Abort(std::string("Retired curved wall option: test.") + key);
    std::string incident, law = "spalding";
    bool const curved = trial_options.query("incident_return", incident);
    if (curved || trial_options.contains("wall_law") ||
        trial_options.contains("spalding_viscosity")) {
#if LBM_ENABLE_TEST_HOOKS
      if (!package.has_surfels || incident != "j")
        amrex::Abort("Only incident_return=j is supported for EB2.");
#else
      amrex::Abort("incident_return and wall_law require test hooks.");
#endif
    }
    if (package.has_surfels) {
      int const finest = level_count - 1;
      for (int level = 0; level < level_count; ++level) {
        fluid_boxes.push_back(lbm3d::ReadRefinedFluidBoxes(
            directory, package, level, layouts[level].mapping));
      }
      auto local_transport =
          lbm3d::ReadEbBlocks(directory, package, layouts[finest].mapping);
      using Wall = lbm3d::ibm::detail::CurvedWall;
      auto make_wall = [&] {
        return std::make_unique<Wall>(local_transport, fluid_boxes.back(),
                                      geometries[finest]);
      };
      auto wall = curved ? make_wall() : nullptr;
#if LBM_ENABLE_TEST_HOOKS
      if (curved) {
        auto const& opts = trial_options;
        lbm3d::EbWallParameters parameters;
        opts.query("wall_law", law);
        AMREX_ALWAYS_ASSERT(law == "spalding" || law == "pge");
        parameters.pge = law == "pge";
        opts.query("sample_height", parameters.height);
        int projection = 4, order = 2, shape = 0, filter = 1;
        bool shared = true, enabled = true, isolate = false, rest = false;
        double fraction = 1., memory = 0.;
        opts.query("project_shear", projection);
        opts.query("return_order", order);
        opts.query("return_shape", shape);
        opts.query("stress_filter", filter);
        opts.query("share_traction", shared);
        opts.query("arrival_fraction", fraction);
        opts.query("return_time", memory);
        opts.query("spalding_viscosity", enabled);
        opts.query("isolate_solid", isolate);
        opts.query("rest_solid", rest);
        AMREX_ALWAYS_ASSERT(projection == 4 && order == 2 && shape == 0 &&
                            (filter == 0 || filter == 1) && shared &&
                            fraction == 1. && memory == 0 && enabled &&
                            (!rest || isolate) && level_count == 4 &&
                            lbm3d::BodyForceZero(package.uniform_body_force));
        wall->SelectOuter(local_transport, fluid_boxes.back(),
                          layouts[finest].boxes, layouts[finest].mapping,
                          geometries[finest].CellSize(0), parameters);
        wall->TestControls(filter, isolate);
        if (rest)
          for (int lev = 0; lev < level_count; ++lev)
            definitions[lev] = lbm3d::MakePackageCaseDefinition(
                package, directory, lev, layouts[lev], &fluid_boxes[lev]);
        amrex::Print() << "WALL_LAW name=" << law
                       << " transition=spalding snapshot=spalding\n"
                       << "WALL_ARRIVAL fraction=1\nWALL_MEMORY "
                          "steps=0\nWALL_SHAPE mode=0\n"
                       << "WALL_RECONSTRUCTION order=2 filter=" << filter
                       << '\n'
                       << "WALL_ISOLATION enabled=" << int(isolate)
                       << "\nWALL_SOLID_REST enabled=" << int(rest) << '\n';
        lbm3d::test::CheckSpecular();
        lbm3d::test::CheckPressureResponse();
        incident_plan = wall->Return();
        opts.query("incident_field", incident_field);
        int skip = 0;
        if (opts.query("return_warmup", skip))
          timing.Start(8 * steps, skip);
        if (ring_interval)
          ring_probe.Start(ring_interval, nu / geometries[finest].CellSize(0));
      } else
        AMREX_ALWAYS_ASSERT(!ring_interval);
#endif
      std::string prefix;
      if (amrex::ParmParse("test").query("wall_probe", prefix)) {
        int interval = steps;
        amrex::ParmParse("test").query("probe_interval", interval);
        // A resolved control observes the same EB2 cuts without installing
        // a collision or return model.
        auto observer = wall ? nullptr : make_wall();
        AMREX_ALWAYS_ASSERT(!prefix.empty());
        probe = std::make_unique<lbm3d::test::WallStateProbe>(
            prefix, interval, (observer ? observer : wall)->Sites(),
            local_transport, wall ? wall->Outer() : nullptr);
      }
      reflected_correction =
          std::make_unique<lbm3d::ibm::ReflectedTransportCorrection>(
              std::move(local_transport), fluid_boxes.back(),
              layouts[finest].boxes, layouts[finest].mapping,
              geometries[finest], collect_loads, std::move(wall));
      amrex::Print() << "EB_WALL closure="
                     << (!curved        ? "resolved"
                         : law == "pge" ? "pge"
                                        : "spalding_viscosity")
                     << " retain_sgs=0 project_shear=" << (curved ? 4 : 0)
                     << '\n';
    }

    bool plate_probe = false, inclined_probe = false;
    amrex::ParmParse("test").query("inclined_probe", inclined_probe);
    amrex::ParmParse("test").query("plate_probe", plate_probe);
#if LBM_ENABLE_TEST_HOOKS
    if (inclined_probe) {
      AMREX_ALWAYS_ASSERT(!plate_probe && level_count == 4 && probe &&
                          wall_audit && collect_loads && reflected_correction &&
                          amrex::ParallelDescriptor::NProcs() == 1);
      lbm3d::test::plate_state = probe.get();
      lbm3d::test::inclined_probe = true;
    }
    if (plate_probe) {
      AMREX_ALWAYS_ASSERT(level_count == 4 && wall_audit && collect_loads &&
                          reflected_correction);
      lbm3d::test::return_probe = lbm3d::test::PlateReturn;
      lbm3d::test::reflected_load_probe = lbm3d::test::PlateImpulse;
      lbm3d::test::plate_state = probe.get();
    }
#else
    AMREX_ALWAYS_ASSERT(!plate_probe && !inclined_probe);
#endif

    lbm3d::FixedHierarchyDriver driver(
        parameters, physics, std::move(definitions), std::move(geometries),
        std::move(layouts));
    std::vector<lbm3d::LBM3D const*> solvers;
    solvers.reserve(level_count);
    for (int level = 0; level < level_count; ++level) {
      solvers.push_back(&driver.Level(level));
    }
    std::unique_ptr<lbm3d::ibm::CompositeFluidVolumeCorrection>
        volume_correction;
    std::optional<StepLedger> ledger;
    driver.Run(
        [&](lbm3d::FixedHierarchyDriver const& current_driver) {
          if (wall_audit)
            InspectLevel(0, current_driver.Level(0));
          if (probe && !plate_probe && !inclined_probe)
            probe->SampleStep(current_driver.Level(level_count - 1),
                              current_driver.Level(0).Step());
          if (!reflected_correction || !collect_loads) {
            return;
          }
          auto const local_force =
              reflected_correction->AccumulatedLocalBodyImpulse();
          auto const local_torque =
              reflected_correction->AccumulatedLocalBodyTorqueImpulse();
          double loads[6]{local_force[0],  local_force[1],  local_force[2],
                          local_torque[0], local_torque[1], local_torque[2]};
          for (double& value : loads) {
            amrex::ParallelDescriptor::ReduceRealSum(value);
            value /= current_driver.Level(0).TimeStep();
            AMREX_ALWAYS_ASSERT(std::isfinite(value));
          }
          amrex::Print() << std::setprecision(17) << "REFINED_SURFEL_LOAD step="
                         << current_driver.Level(0).Step()
                         << " force=" << loads[0] << ',' << loads[1] << ','
                         << loads[2] << " torque=" << loads[3] << ','
                         << loads[4] << ',' << loads[5] << '\n';
#if LBM_ENABLE_TEST_HOOKS
          ring_probe.FinishStep(current_driver.Level(0).Step(), loads[0],
                                current_driver.Level(0).TimeStep());
#endif
          if (ledger) {
            auto const fluid = FluidTotals(current_driver, *volume_correction);
            auto const incoming =
                ReceivedBoundaryFlux(current_driver.Level(0), package.boundary);
            Four residual{};
            Four body_impulse{};
            Four open_exchange{};
            for (int component = 0; component < 4; ++component) {
              body_impulse[component] =
                  component == 0 ? 0.0
                                 : loads[component - 1] *
                                       current_driver.Level(0).TimeStep();
              open_exchange[component] =
                  incoming[component] - ledger->previous_sent[component];
              residual[component] =
                  fluid[component] - ledger->previous_fluid[component] +
                  body_impulse[component] - open_exchange[component];
            }
            amrex::Print() << std::setprecision(17)
                           << "REFINED_SURFEL_LEDGER step="
                           << current_driver.Level(0).Step()
                           << " mass_residual=" << residual[0]
                           << " momentum_residual=" << residual[1] << ','
                           << residual[2] << ',' << residual[3]
                           << " fluid_mass=" << fluid[0]
                           << " body_impulse=" << body_impulse[1] << ','
                           << body_impulse[2] << ',' << body_impulse[3]
                           << " open_exchange=" << open_exchange[0] << ','
                           << open_exchange[1] << ',' << open_exchange[2] << ','
                           << open_exchange[3] << '\n';
            double const tolerance = 1.0e-9 * fluid[0];
            for (double const component : residual) {
              AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
                  std::isfinite(component) && std::abs(component) <= tolerance,
                  "EB2 coarse-step mass or momentum ledger does not close.");
            }
            ledger->previous_fluid = fluid;
            ledger->previous_sent =
                SentBoundaryFlux(current_driver.Level(0), package.boundary);
          }
          reflected_correction->ResetAccumulatedLoad();
        },
        reflected_correction.get(),
        [&](lbm3d::FixedHierarchyDriver const& initialized) {
          if (wall_audit)
            for (int level = 0; level < level_count; ++level)
              InspectLevel(level, initialized.Level(level));
          if (reflected_correction) {
            reflected_correction->Initialize(
                initialized.Level(level_count - 1).DistributionState());
          }
          if ((plate_probe || inclined_probe) && probe)
            probe->SampleStep(initialized.Level(level_count - 1), 0);
          if (fluid_boxes.empty()) {
            return;
          }
          std::vector<lbm3d::DistributionFab const*> distributions;
          std::vector<amrex::Real> cell_volumes;
          for (int level = 0; level < level_count; ++level) {
            auto const& solver = initialized.Level(level);
            distributions.push_back(&solver.DistributionState());
            amrex::Real volume = 1.0;
            for (int axis = 0; axis < 3; ++axis) {
              volume *= solver.DomainGeometry().CellSize(axis);
            }
            cell_volumes.push_back(volume);
          }
          volume_correction =
              std::make_unique<lbm3d::ibm::CompositeFluidVolumeCorrection>(
                  std::move(fluid_boxes), std::move(distributions),
                  std::move(cell_volumes));
          if (reflected_correction && collect_loads && ledger_supported) {
            ledger = StepLedger{
                FluidTotals(initialized, *volume_correction),
                SentBoundaryFlux(initialized.Level(0), package.boundary)};
          }
        });

#if LBM_ENABLE_TEST_HOOKS
    peak_children = nullptr;
    lbm3d::test::hierarchy_step_probe = nullptr;
    lbm3d::test::return_probe = nullptr;
    lbm3d::test::reflected_load_probe = nullptr;
    lbm3d::test::inclined_probe = false;
    lbm3d::test::plate_state = nullptr;
#endif
    std::ostringstream level_steps;
    for (int level = 0; level < level_count; ++level) {
      int const expected = steps * (1 << level);
      auto const& solver = driver.Level(level);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          solver.Step() == expected &&
              std::abs(solver.Time() - driver.Level(0).Time()) <=
                  1.e-12 * std::max(1.0, driver.Level(0).Time()),
          "Refined subcycles must reach the same physical time.");
      level_steps << (level == 0 ? "" : ",") << solver.Step();
    }
    lbm3d::CompositeStateSampler const sampler(driver);
    auto const state = sampler.CheckState();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        state.Valid(), "Invalid final physical state at level " +
                           std::to_string(state.level) + ", direction " +
                           std::to_string(state.first_direction) + ".");
    auto const moments = sampler.Moments();
    auto const& coarse = driver.Level(0);
    double cell_volume = 1.0;
    for (int axis = 0; axis < 3; ++axis) {
      cell_volume *= coarse.DomainGeometry().CellSize(axis);
    }
    double const domain_volume =
        coarse.DomainGeometry().Domain().numPts() * cell_volume;
    double missing_volume = 0.0;
    double missing_mass = 0.0;
    if (volume_correction) {
      missing_volume = volume_correction->MissingFluidVolume();
      std::vector<lbm3d::PhysicalPopulationReader> readers;
      readers.reserve(level_count);
      for (auto const* solver : solvers) {
        readers.push_back(solver->MakePhysicalPopulationReader());
      }
      missing_mass = volume_correction->MissingFluidMass(readers);
    }
    double const fluid_volume = domain_volume - missing_volume;
    double const fluid_mass = moments.mass - missing_mass;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::isfinite(fluid_mass) && fluid_volume > 0.0 && fluid_mass > 0.0 &&
            fluid_mass < 2.0 * fluid_volume,
        "Composite fluid mass must be finite and physically bounded.");

#if LBM_ENABLE_TEST_HOOKS
    if (incident_plan)
      lbm3d::ibm::detail::IncidentAccess::Check(*incident_plan, 8 * steps);
    timing.Finish();
    if (incident_field)
      lbm3d::test::StreamHierarchyField(solvers);
#endif
    if (!wall_audit)
      lbm3d::test::StreamHierarchyField(solvers);
    amrex::Print() << std::setprecision(17) << "REFINED_SURFEL_CHECK ranks="
                   << amrex::ParallelDescriptor::NProcs()
                   << " surfels=" << (reflected_correction ? 1 : 0)
                   << " level_steps=" << level_steps.str()
                   << " time=" << coarse.Time()
                   << " coarse_dt=" << coarse.TimeStep()
                   << " fluid_volume=" << fluid_volume
                   << " fluid_mass=" << fluid_mass << '\n';
  }
  // AMReX owns MPI. Report each process only after local teardown has returned.
  auto const start = std::chrono::steady_clock::now();
  amrex::Finalize();
  auto const elapsed = std::chrono::steady_clock::now() - start;
  int finalized = 0;
  if (MPI_Finalized(&finalized) != MPI_SUCCESS || !finalized) {
    return 1;
  }
  std::fprintf(
      stderr, "REFINED_SURFEL_EXIT rank=%d pid=%ld teardown_us=%lld\n", rank,
      static_cast<long>(getpid()),
      static_cast<long long>(
          std::chrono::duration_cast<std::chrono::microseconds>(elapsed)
              .count()));
  if (rank == 0) {
    std::puts("REFINED_SURFEL_PASS");
  }
  return 0;
}
