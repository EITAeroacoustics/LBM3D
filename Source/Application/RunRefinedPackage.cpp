#include "RunRefinedPackage.H"

#include "PackageInitialState.H"
#include "RunDiagnostics.H"
#include "SolverInput.H"
#include "SurfelRunChecks.H"

#include <CasePackage.H>
#include <CompositeFluidVolumeCorrection.H>
#include <FixedHierarchyDriver.H>
#include <LBM3D.H>
#include <PhysicalPopulations.H>
#include <ReflectedTransportCorrection.H>
#include <SurfelData.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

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
  SpongeInputMode const sponge_mode =
      !package.sponge_layout.boxes.empty()
          ? SpongeInputMode::Precomputed
          : (package.boundary.inlet_sponge_width_cells > 0 ||
                     package.boundary.outlet_sponge_width_cells > 0
                 ? SpongeInputMode::LegacyWidths
                 : SpongeInputMode::None);
  auto const parameters = ReadSolverParameters(sponge_mode);

  std::vector<CaseDefinition> definitions;
  std::vector<amrex::Geometry> geometries;
  std::vector<GridLayout> layouts;
  definitions.reserve(level_count);
  geometries.reserve(level_count);
  layouts.reserve(level_count);
  for (int level = 0; level < level_count; ++level) {
    GridLayout layout{LevelBoxes(package, level),
                      SelectLevelMapping(package, level, mapping_detail)};
    definitions.push_back(
        MakePackageCaseDefinition(package, directory, level, layout));
    geometries.push_back(LevelGeometry(package, level));
    layouts.push_back(std::move(layout));
  }
  RunDiagnostics diagnostics(geometries.back());
  diagnostics.ValidateRefinedOptions();

  std::unique_ptr<ibm::ReflectedTransportCorrection> reflected_correction;
  std::vector<std::vector<SurfelBoxData>> fluid_boxes_by_level;
  int load_interval = 0;
  if (package.has_surfels) {
    amrex::ParmParse("ibm").query("load_interval", load_interval);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(load_interval >= 0,
                                     "ibm.load_interval must be nonnegative.");
    int const finest_level = level_count - 1;
    // V13/V14 Surfel packages always contain fluid-volume records on all
    // levels; V10 has no Surfels.
    fluid_boxes_by_level.reserve(level_count);
    for (int level = 0; level < finest_level; ++level) {
      fluid_boxes_by_level.push_back(ReadRefinedFluidBoxes(
          directory, package, level, layouts[level].mapping));
    }
    auto local_surfels =
        ReadRefinedSurfelBoxes(directory, package, layouts.back().mapping);
    ValidateSurfelSpongeSeparation(local_surfels, geometries.back().Domain(),
                                   package.boundary.inlet_sponge_width_cells,
                                   package.boundary.outlet_sponge_width_cells,
                                   finest_level);
    auto local_transport =
        ReadRefinedTransportBoxes(directory, package, layouts.back().mapping);
    reflected_correction = std::make_unique<ibm::ReflectedTransportCorrection>(
        std::move(local_transport), local_surfels, layouts.back().boxes,
        layouts.back().mapping, geometries.back(), load_interval == 1);
    std::vector<SurfelBoxData> finest_fluid_boxes;
    finest_fluid_boxes.reserve(local_surfels.size());
    for (auto& box : local_surfels) {
      finest_fluid_boxes.push_back(
          {box.box_id, std::move(box.fluid_cells), {}});
    }
    fluid_boxes_by_level.push_back(std::move(finest_fluid_boxes));
    auto const center = reflected_correction->MomentCenter();
    amrex::Print() << std::setprecision(17)
                   << "LBM_IBM_MOMENT_CENTER x=" << center[0]
                   << " y=" << center[1] << " z=" << center[2] << '\n';
  }

  double base_volume = geometries.front().Domain().numPts();
  for (int axis = 0; axis < 3; ++axis) {
    base_volume *= geometries.front().CellSize(axis);
  }
  diagnostics.ValidateTimingRun(parameters, load_interval);
  FixedHierarchyDriver driver(parameters, std::move(definitions),
                              std::move(geometries), std::move(layouts));
  std::unique_ptr<ibm::CompositeFluidVolumeCorrection> fluid_correction;
  std::vector<LBM3D const*> level_solvers;
  level_solvers.reserve(level_count);
  for (int level = 0; level < level_count; ++level) {
    level_solvers.push_back(&driver.Level(level));
  }
  auto print_ibm_mass = [&](FixedHierarchyDriver const& current,
                            char const* label, double composite_mass) {
    std::vector<PhysicalPopulationReader> readers;
    readers.reserve(level_count);
    for (int level = 0; level < level_count; ++level) {
      readers.push_back(current.Level(level).MakePhysicalPopulationReader());
    }
    double const missing_mass = fluid_correction->MissingFluidMass(readers);
    double const missing_volume = fluid_correction->MissingFluidVolume();
    double const fluid_mass = composite_mass - missing_mass;
    double const fluid_volume = base_volume - missing_volume;
    amrex::Print() << std::setprecision(17) << label
                   << " step=" << current.Level(0).Step()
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
                 << " ratio=2 nu=" << parameters.nu;
  if (sponge_mode == SpongeInputMode::Precomputed) {
    amrex::Print() << " sponge_mode=precomputed sparse_cells="
                   << package.sponge_layout.boxes.numPts()
                   << " sponge_overlap=rss_local_max_cap";
  } else if (sponge_mode == SpongeInputMode::LegacyWidths) {
    amrex::Print() << " sponge_mode=legacy_widths inlet_sponge_strength="
                   << parameters.sponge_strengths.inlet
                   << " outlet_sponge_strength="
                   << parameters.sponge_strengths.outlet;
  } else {
    amrex::Print() << " sponge_mode=none";
  }
  amrex::Print() << '\n';
  std::function<void(FixedHierarchyDriver const&)> observe_step;
  if (diagnostics.ObservesSteps() || load_interval > 0) {
    observe_step = [&](FixedHierarchyDriver const& current) {
      std::optional<double> composite_mass;
      if (diagnostics.ObservesSteps()) {
        composite_mass =
            diagnostics.AfterStep(level_solvers, current.CoveredRegions());
      }
      if (reflected_correction) {
        int const step = current.Level(0).Step();
        if (composite_mass) {
          print_ibm_mass(current, "LBM_IBM_FLUID_MASS", *composite_mass);
        }
        if (load_interval > 0) {
          if (step % load_interval == 0) {
            auto const local_force =
                reflected_correction->AccumulatedLocalBodyImpulse();
            auto const local_torque =
                reflected_correction->AccumulatedLocalBodyTorqueImpulse();
            ReduceAndPrintIbmLoad(step, current.Level(0).TimeStep(),
                                  local_force, local_torque);
          }
          // Each sample is one coarse step, including its fine substeps.
          // Discard unsampled steps before enabling the next sampled step.
          reflected_correction->ResetAccumulatedLoad();
          reflected_correction->SetCollectLoads(step % load_interval ==
                                                load_interval - 1);
        }
      }
    };
  }
  driver.Run(observe_step, reflected_correction.get(),
             [&](FixedHierarchyDriver const& initialized) {
               if (reflected_correction) {
                 reflected_correction->Initialize(
                     initialized.Level(level_count - 1).DistributionState());
               }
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
                 cell_volumes.push_back(cell_size[0] * cell_size[1] *
                                        cell_size[2]);
               }
               fluid_correction =
                   std::make_unique<ibm::CompositeFluidVolumeCorrection>(
                       std::move(fluid_boxes_by_level),
                       std::move(distributions), std::move(cell_volumes));
             });
  double const final_composite_mass =
      diagnostics.Finish(level_solvers, driver.CoveredRegions());
  if (reflected_correction) {
    print_ibm_mass(driver, "LBM_IBM_MASS", final_composite_mass);
  }
  amrex::Print() << "LBM_PRECISION real_bytes=" << sizeof(amrex::Real) << '\n';
  std::ostringstream step_counts;
  for (int level = 0; level < level_count; ++level) {
    step_counts << (level == 0 ? "" : ",") << driver.Level(level).Step();
  }
  amrex::Print() << "CASE PACKAGE completed step=" << driver.Level(0).Step()
                 << " time=" << driver.Level(0).Time()
                 << " fine_step=" << driver.Level(level_count - 1).Step()
                 << " level_steps=" << step_counts.str() << '\n';
}

} // namespace lbm3d
