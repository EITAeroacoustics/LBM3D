#include <CasePackage.H>
#include <CompositeMetrics.H>
#include <Driver.H>
#include <InitialStateWriter.H>
#include <SurfelCorrection.H>

#include "../Core/RefinementFieldStream.H"

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

lbm3d::CaseDefinition
MakeCaseDefinition(lbm3d::LoadedCasePackage const& package,
                   std::string const& directory, int level,
                   lbm3d::GridLayout const& layout) {
  lbm3d::CaseDefinition definition;
  definition.boundary = package.boundary;
  if (level > 0) {
    definition.boundary.sponge_width_cells = 0;
  }
  definition.uniform_body_force = package.uniform_body_force;
  definition.initial_condition = [directory, level, boxes = layout.boxes,
                                  mapping = layout.mapping](
                                     lbm3d::InitialStateWriter& writer) {
    amrex::MultiFab macros(boxes, mapping, 4, 0,
                           amrex::MFInfo().SetArena(amrex::The_Cpu_Arena()));
    lbm3d::ReadLevelInitialMacros(directory, level, macros);
    writer.FillFromMacroField(macros);
  };
  return definition;
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    std::string directory;
    amrex::ParmParse("package").get("path", directory);
    auto const package = lbm3d::ReadCasePackage(directory);
    int const level_count = lbm3d::LevelCount(package);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        level_count == 4, "Refined Surfel contract requires four levels.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !package.has_surfels || package.surfel_level == level_count - 1,
        "Refined Surfel contract requires Surfels on the finest level.");

    int steps = 10;
    amrex::ParmParse("test").query("steps", steps);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(steps >= 0,
                                     "test.steps must be nonnegative.");
    amrex::Real nu = 0.1;
    amrex::ParmParse("physics").query("nu", nu);
    lbm3d::SolverParameters parameters(nu);
    parameters.max_step = steps;
    amrex::AmrInfo mesh_info;
    mesh_info.blocking_factor = {package.blocking_factor};
    mesh_info.max_grid_size = {package.max_grid_size};

    std::vector<lbm3d::CaseDefinition> definitions;
    std::vector<amrex::Geometry> geometries;
    std::vector<lbm3d::GridLayout> layouts;
    std::vector<amrex::Box> covered_regions;
    definitions.reserve(level_count);
    geometries.reserve(level_count);
    layouts.reserve(level_count);
    covered_regions.reserve(level_count - 1);
    for (int level = 0; level < level_count; ++level) {
      lbm3d::GridLayout layout{lbm3d::LevelBoxes(package, level),
                               lbm3d::SelectLevelMapping(package, level),
                               level == 0};
      definitions.push_back(
          MakeCaseDefinition(package, directory, level, layout));
      geometries.push_back(lbm3d::LevelGeometry(package, level));
      layouts.push_back(std::move(layout));
      if (level > 0) {
        covered_regions.push_back(
            package.refined_levels[level - 1].coarse_region);
      }
    }

    std::unique_ptr<lbm3d::ibm::SurfelCorrection> correction;
    if (package.has_surfels) {
      int const finest = level_count - 1;
      auto local_surfels = lbm3d::ReadRefinedSurfelBoxes(
          directory, package, layouts[finest].mapping);
      correction = std::make_unique<lbm3d::ibm::SurfelCorrection>(
          std::move(local_surfels), layouts[finest].boxes,
          layouts[finest].mapping, geometries[finest]);
    }

    lbm3d::RefinedDriver driver(parameters, std::move(definitions),
                                std::move(geometries), mesh_info,
                                std::move(layouts), covered_regions);
    std::vector<lbm3d::LBM3D const*> solvers;
    solvers.reserve(level_count);
    for (int level = 0; level < level_count; ++level) {
      solvers.push_back(&driver.Level(level));
    }
    driver.Run(
        [&](lbm3d::RefinedDriver const& current_driver) {
          if (!correction) {
            return;
          }
          auto const local_force = correction->AccumulatedLocalBodyImpulse();
          auto const local_torque =
              correction->AccumulatedLocalBodyTorqueImpulse();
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
          correction->ResetAccumulatedLoad();
        },
        correction.get());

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
    auto const moments =
        lbm3d::ComputeCompositeMoments(solvers, covered_regions);
    auto const& coarse = driver.Level(0);
    auto const& finest = driver.Level(level_count - 1);
    double cell_volume = 1.0;
    for (int axis = 0; axis < 3; ++axis) {
      cell_volume *= coarse.DomainGeometry().CellSize(axis);
    }
    double const domain_volume =
        coarse.DomainGeometry().Domain().numPts() * cell_volume;
    double missing_volume = 0.0;
    double missing_mass = 0.0;
    if (correction) {
      missing_volume = correction->MissingFluidVolume();
      missing_mass = correction->MissingFluidMass(
          finest.DistributionState(), finest.MakePhysicalPopulationReader(),
          finest.RelaxationTime());
    }
    double const fluid_volume = domain_volume - missing_volume;
    double const fluid_mass = moments.mass - missing_mass;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::isfinite(fluid_mass) && fluid_volume > 0.0 && fluid_mass > 0.0 &&
            fluid_mass < 2.0 * fluid_volume,
        "Composite fluid mass must be finite and physically bounded.");

    lbm3d::test::StreamHierarchyField(solvers);
    amrex::Print() << std::setprecision(17) << "REFINED_SURFEL_CHECK ranks="
                   << amrex::ParallelDescriptor::NProcs()
                   << " surfels=" << (correction ? 1 : 0)
                   << " level_steps=" << level_steps.str()
                   << " time=" << coarse.Time()
                   << " coarse_dt=" << coarse.TimeStep()
                   << " fluid_volume=" << fluid_volume
                   << " fluid_mass=" << fluid_mass << '\n';
    amrex::Print() << "REFINED_SURFEL_PASS\n";
  }
  amrex::Finalize();
  return 0;
}
