#include "RunRefinedPackage.H"

#include "CompositeMetrics.H"
#include "RunDiagnostics.H"
#include "SolverInput.H"

#include <CasePackage.H>
#include <Driver.H>
#include <InitialStateWriter.H>
#include <SurfelCorrection.H>

#include <AMReX_Arena.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <array>
#include <cstdint>
#include <iomanip>
#include <memory>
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
  if (level > 0) {
    // Every fine patch is inset from the physical x faces. Keep the sponge
    // only on L0, where its width is specified in coarse cells.
    definition.boundary.sponge_width_cells = 0;
  }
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

void CheckSurfelSpongeSeparation(std::vector<SurfelBoxData> const& boxes,
                                 amrex::Box const& fine_domain,
                                 int coarse_width, int finest_level) {
  if (coarse_width == 0) {
    return;
  }
  std::int64_t const fine_width = std::int64_t{coarse_width} << finest_level;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      fine_width < fine_domain.length(0) / 2,
      "Case sponge width must leave a nonempty undamped x region.");
  std::int64_t const first_undamped = fine_domain.smallEnd(0) + fine_width;
  std::int64_t const last_undamped = fine_domain.bigEnd(0) - fine_width;
  auto check = [&](std::array<int, 3> const& cell) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        cell[0] > first_undamped && cell[0] < last_undamped,
        "Surfel support must be separated from the x sponge by one fine "
        "cell.");
  };
  for (auto const& box : boxes) {
    for (auto const& fluid_cell : box.fluid_cells) {
      check(fluid_cell.cell);
    }
    for (auto const& direction : box.directions) {
      check(direction.surfel_cell);
      for (auto const& support : direction.supports) {
        check(support.source_cell);
      }
    }
  }
}

} // namespace

void RunRefinedPackage(std::string const& directory,
                       LoadedCasePackage const& package, bool mapping_detail) {
  int const level_count = LevelCount(package);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      level_count >= 2, "A refined run requires at least two levels.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      package.uniform_body_force.x == 0.0 &&
          package.uniform_body_force.y == 0.0 &&
          package.uniform_body_force.z == 0.0,
      "Fixed refinement currently requires zero body force.");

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

  std::unique_ptr<ibm::SurfelCorrection> surfel_correction;
  int load_interval = 0;
  if (package.has_surfels) {
    int const finest_level = level_count - 1;
    auto local_surfels =
        ReadRefinedSurfelBoxes(directory, package, layouts.back().mapping);
    CheckSurfelSpongeSeparation(local_surfels, geometries.back().Domain(),
                                package.boundary.sponge_width_cells,
                                finest_level);
    surfel_correction = std::make_unique<ibm::SurfelCorrection>(
        std::move(local_surfels), layouts.back().boxes, layouts.back().mapping,
        geometries.back());
    amrex::ParmParse("ibm").query("load_interval", load_interval);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(load_interval >= 0,
                                     "ibm.load_interval must be nonnegative.");
    auto const center = surfel_correction->MomentCenter();
    amrex::Print() << std::setprecision(17)
                   << "LBM_IBM_MOMENT_CENTER x=" << center[0]
                   << " y=" << center[1] << " z=" << center[2] << '\n';
  }

  amrex::AmrInfo mesh_info;
  mesh_info.blocking_factor = {package.blocking_factor};
  mesh_info.max_grid_size = {package.max_grid_size};
  double base_volume = geometries.front().Domain().numPts();
  for (int axis = 0; axis < 3; ++axis) {
    base_volume *= geometries.front().CellSize(axis);
  }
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
  auto print_ibm_mass = [&](char const* label) {
    auto const& finest = driver.Level(level_count - 1);
    double const missing_mass = surfel_correction->MissingFluidMass(
        finest.DistributionState(), finest.MakePhysicalPopulationReader(),
        finest.RelaxationTime());
    double const fluid_mass =
        ComputeCompositeMoments(level_solvers, driver.CoveredRegions()).mass -
        missing_mass;
    double const fluid_volume =
        base_volume - surfel_correction->MissingFluidVolume();
    amrex::Print() << std::setprecision(17) << label
                   << " step=" << driver.Level(0).Step()
                   << " fluid_volume=" << fluid_volume
                   << " fluid_mass=" << fluid_mass << '\n';
  };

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
  driver.Run(
      [&](RefinedDriver const&) {
        if (diagnostics.ObservesSteps()) {
          diagnostics.AfterStep(level_solvers, driver.CoveredRegions());
        }
        if (surfel_correction) {
          int const step = driver.Level(0).Step();
          int const metrics_interval = diagnostics.MetricsInterval();
          if (metrics_interval > 0 &&
              (step == 1 || step % metrics_interval == 0)) {
            print_ibm_mass("LBM_IBM_FLUID_MASS");
          }
          if (load_interval > 0 && step % load_interval == 0) {
            auto const local_force =
                surfel_correction->AccumulatedLocalBodyImpulse();
            auto const local_torque =
                surfel_correction->AccumulatedLocalBodyTorqueImpulse();
            double loads[6]{local_force[0],  local_force[1],  local_force[2],
                            local_torque[0], local_torque[1], local_torque[2]};
            for (double& load : loads) {
              amrex::ParallelDescriptor::ReduceRealSum(load);
              load /= driver.Level(0).TimeStep();
            }
            amrex::Print() << std::setprecision(17)
                           << "LBM_IBM_LOAD step=" << step
                           << " force=" << loads[0] << ',' << loads[1] << ','
                           << loads[2] << " torque=" << loads[3] << ','
                           << loads[4] << ',' << loads[5] << '\n';
          }
          surfel_correction->ResetAccumulatedLoad();
        }
      },
      surfel_correction.get());
  diagnostics.Finish(level_solvers, driver.CoveredRegions());
  if (surfel_correction) {
    print_ibm_mass("LBM_IBM_MASS");
  }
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
