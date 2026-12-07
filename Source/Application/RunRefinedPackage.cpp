#include "RunRefinedPackage.H"

#include "PackageInitialState.H"
#include "RunDiagnostics.H"
#include "SolverInput.H"
#include "SurfelRunChecks.H"

#include <CasePackage.H>
#include <CompositeFluidVolumeCorrection.H>
#include <Driver.H>
#include <PhysicalPopulations.H>
#include <PopulationStepCorrection.H>
#include <ReflectedTransportCorrection.H>
#include <SurfelCorrection.H>

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <array>
#include <functional>
#include <iomanip>
#include <memory>
#include <optional>
#include <sstream>
#include <utility>
#include <vector>

namespace lbm3d {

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
  std::vector<amrex::BoxArray> covered_regions;
  definitions.reserve(level_count);
  geometries.reserve(level_count);
  layouts.reserve(level_count);
  covered_regions.reserve(level_count - 1);
  for (int level = 0; level < level_count; ++level) {
    GridLayout layout{LevelBoxes(package, level),
                      SelectLevelMapping(package, level, mapping_detail),
                      level == 0};
    definitions.push_back(
        MakePackageCaseDefinition(package, directory, level, layout));
    geometries.push_back(LevelGeometry(package, level));
    layouts.push_back(std::move(layout));
    if (level > 0) {
      amrex::BoxArray covered = layouts.back().boxes;
      covered.coarsen(2);
      covered_regions.push_back(std::move(covered));
    }
  }
  auto const parameters = ReadSolverParameters();
  RunDiagnostics diagnostics(geometries.back());
  diagnostics.ValidateRefinedOptions();

  std::unique_ptr<ibm::SurfelCorrection> surfel_correction;
  std::unique_ptr<ibm::ReflectedTransportCorrection> reflected_correction;
  std::vector<std::vector<SurfelBoxData>> fluid_boxes_by_level;
  int load_interval = 0;
  if (package.has_surfels) {
    amrex::ParmParse("ibm").query("load_interval", load_interval);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(load_interval >= 0,
                                     "ibm.load_interval must be nonnegative.");
    int const finest_level = level_count - 1;
    if (package.has_fluid_volume_records) {
      fluid_boxes_by_level.reserve(level_count);
      for (int level = 0; level < finest_level; ++level) {
        fluid_boxes_by_level.push_back(ReadRefinedFluidBoxes(
            directory, package, level, layouts[level].mapping));
      }
    }
    auto local_surfels =
        ReadRefinedSurfelBoxes(directory, package, layouts.back().mapping);
    if (package.has_fluid_volume_records) {
      std::vector<SurfelBoxData> finest_fluid_boxes;
      finest_fluid_boxes.reserve(local_surfels.size());
      for (auto const& box : local_surfels) {
        finest_fluid_boxes.push_back({box.box_id, box.fluid_cells, {}});
      }
      fluid_boxes_by_level.push_back(std::move(finest_fluid_boxes));
    }
    ValidateSurfelSpongeSeparation(local_surfels, geometries.back().Domain(),
                                   package.boundary.inlet_sponge_width_cells,
                                   package.boundary.outlet_sponge_width_cells,
                                   finest_level);
    std::array<double, 3> center{};
    if (package.has_reflected_transport) {
      auto local_transport =
          ReadRefinedTransportBoxes(directory, package, layouts.back().mapping);
      reflected_correction =
          std::make_unique<ibm::ReflectedTransportCorrection>(
              std::move(local_transport), std::move(local_surfels),
              layouts.back().boxes, layouts.back().mapping, geometries.back(),
              load_interval > 0);
      center = reflected_correction->MomentCenter();
    } else {
      surfel_correction = std::make_unique<ibm::SurfelCorrection>(
          std::move(local_surfels), layouts.back().boxes,
          layouts.back().mapping, geometries.back(), load_interval > 0);
      center = surfel_correction->MomentCenter();
    }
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
  diagnostics.ValidateTimingRun(parameters, load_interval);
  FixedHierarchyDriver driver(parameters, std::move(definitions),
                              std::move(geometries), mesh_info,
                              std::move(layouts), std::move(covered_regions));
  std::unique_ptr<ibm::CompositeFluidVolumeCorrection> fluid_correction;
  std::vector<LBM3D const*> level_solvers;
  level_solvers.reserve(level_count);
  for (int level = 0; level < level_count; ++level) {
    level_solvers.push_back(&driver.Level(level));
  }
  auto print_ibm_mass = [&](char const* label, double composite_mass) {
    auto const& finest = driver.Level(level_count - 1);
    double missing_mass;
    double missing_volume;
    if (fluid_correction) {
      std::vector<PhysicalPopulationReader> readers;
      readers.reserve(level_count);
      for (int level = 0; level < level_count; ++level) {
        readers.push_back(driver.Level(level).MakePhysicalPopulationReader());
      }
      missing_mass = fluid_correction->MissingFluidMass(readers);
      missing_volume = fluid_correction->MissingFluidVolume();
    } else {
      missing_mass = surfel_correction->MissingFluidMass(
          finest.DistributionState(), finest.MakePhysicalPopulationReader());
      missing_volume = surfel_correction->MissingFluidVolume();
    }
    double const fluid_mass = composite_mass - missing_mass;
    double const fluid_volume = base_volume - missing_volume;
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
  auto set_collect_loads = [&](bool enabled) {
    if (reflected_correction) {
      reflected_correction->SetCollectLoads(enabled);
    } else if (surfel_correction) {
      surfel_correction->SetCollectLoads(enabled);
    }
  };
  set_collect_loads(load_interval == 1);
  std::function<void(FixedHierarchyDriver const&)> observe_step;
  if (diagnostics.ObservesSteps() || load_interval > 0) {
    observe_step = [&](FixedHierarchyDriver const&) {
      std::optional<double> composite_mass;
      if (diagnostics.ObservesSteps()) {
        composite_mass =
            diagnostics.AfterStep(level_solvers, driver.CoveredRegions());
      }
      if (surfel_correction || reflected_correction) {
        int const step = driver.Level(0).Step();
        if (composite_mass) {
          print_ibm_mass("LBM_IBM_FLUID_MASS", *composite_mass);
        }
        if (load_interval > 0) {
          if (step % load_interval == 0) {
            auto const local_force =
                reflected_correction
                    ? reflected_correction->AccumulatedLocalBodyImpulse()
                    : surfel_correction->AccumulatedLocalBodyImpulse();
            auto const local_torque =
                reflected_correction
                    ? reflected_correction->AccumulatedLocalBodyTorqueImpulse()
                    : surfel_correction->AccumulatedLocalBodyTorqueImpulse();
            ReduceAndPrintIbmLoad(step, driver.Level(0).TimeStep(), local_force,
                                  local_torque);
          }
          // Each sample is one coarse step, including its fine substeps.
          // Discard unsampled steps before enabling the next sampled step.
          if (reflected_correction) {
            reflected_correction->ResetAccumulatedLoad();
          } else {
            surfel_correction->ResetAccumulatedLoad();
          }
          set_collect_loads(step % load_interval == load_interval - 1);
        }
      }
    };
  }
  driver.Run(
      observe_step,
      reflected_correction
          ? static_cast<PopulationStepCorrection*>(reflected_correction.get())
          : static_cast<PopulationStepCorrection*>(surfel_correction.get()),
      [&](FixedHierarchyDriver const& initialized) {
        if (fluid_boxes_by_level.empty()) {
          return;
        }
        std::vector<DistributionFab const*> distributions;
        std::vector<amrex::Real> cell_volumes;
        distributions.reserve(level_count);
        cell_volumes.reserve(level_count);
        for (int level = 0; level < level_count; ++level) {
          auto const& solver = initialized.Level(level);
          distributions.push_back(&solver.DistributionState());
          auto const cell_size = solver.DomainGeometry().CellSizeArray();
          cell_volumes.push_back(cell_size[0] * cell_size[1] * cell_size[2]);
        }
        fluid_correction =
            std::make_unique<ibm::CompositeFluidVolumeCorrection>(
                std::move(fluid_boxes_by_level), std::move(distributions),
                std::move(cell_volumes));
      });
  double const final_composite_mass =
      diagnostics.Finish(level_solvers, driver.CoveredRegions());
  if (surfel_correction || reflected_correction) {
    print_ibm_mass("LBM_IBM_MASS", final_composite_mass);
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
