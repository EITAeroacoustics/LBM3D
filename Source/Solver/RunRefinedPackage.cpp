#include "RunRefinedPackage.H"

#include "CompositeMetrics.H"
#include "RunDiagnostics.H"
#include "SolverInput.H"

#include <CasePackage.H>
#include <CompositeFluidVolumeCorrection.H>
#include <Driver.H>
#include <InitialStateWriter.H>
#include <PhysicalPopulations.H>
#include <PopulationStepCorrection.H>
#include <ReflectedTransportCorrection.H>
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
    definition.boundary.inlet_sponge_width_cells = 0;
    definition.boundary.outlet_sponge_width_cells = 0;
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
                                 int coarse_inlet_width,
                                 int coarse_outlet_width, int finest_level) {
  if (coarse_inlet_width == 0 && coarse_outlet_width == 0) {
    return;
  }
  std::int64_t const fine_inlet_width = std::int64_t{coarse_inlet_width}
                                        << finest_level;
  std::int64_t const fine_outlet_width = std::int64_t{coarse_outlet_width}
                                         << finest_level;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      fine_inlet_width + fine_outlet_width < fine_domain.length(0),
      "Case sponge width must leave a nonempty undamped x region.");
  std::int64_t const first_undamped =
      fine_domain.smallEnd(0) + fine_inlet_width;
  std::int64_t const last_undamped = fine_domain.bigEnd(0) - fine_outlet_width;
  auto check = [&](std::array<int, 3> const& cell) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        (coarse_inlet_width == 0 || cell[0] > first_undamped) &&
            (coarse_outlet_width == 0 || cell[0] < last_undamped),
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
        MakeCaseDefinition(package, directory, level, layout));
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
    if (package.version == "LBM3D_CASE_V12" ||
        package.version == "LBM3D_CASE_V13" ||
        package.version == "LBM3D_CASE_V14") {
      fluid_boxes_by_level.reserve(level_count);
      for (int level = 0; level < level_count; ++level) {
        fluid_boxes_by_level.push_back(ReadRefinedFluidBoxes(
            directory, package, level, layouts[level].mapping));
      }
    }
    int const finest_level = level_count - 1;
    auto local_surfels =
        ReadRefinedSurfelBoxes(directory, package, layouts.back().mapping);
    CheckSurfelSpongeSeparation(local_surfels, geometries.back().Domain(),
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
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !diagnostics.Timing() || load_interval == 0 ||
          load_interval > RunDiagnostics::timing_end_step,
      "Pure-step timing requires ibm.load_interval=0 or greater than 60.");
  RefinedDriver driver(parameters, std::move(definitions),
                       std::move(geometries), mesh_info, std::move(layouts),
                       std::move(covered_regions));
  std::unique_ptr<ibm::CompositeFluidVolumeCorrection> fluid_correction;
  std::vector<LBM3D const*> level_solvers;
  level_solvers.reserve(level_count);
  for (int level = 0; level < level_count; ++level) {
    level_solvers.push_back(&driver.Level(level));
  }
  auto print_ibm_mass = [&](char const* label) {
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
          finest.DistributionState(), finest.MakePhysicalPopulationReader(),
          finest.RelaxationTime());
      missing_volume = surfel_correction->MissingFluidVolume();
    }
    double const fluid_mass =
        ComputeCompositeMoments(level_solvers, driver.CoveredRegions()).mass -
        missing_mass;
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
  driver.Run(
      [&](RefinedDriver const&) {
        if (diagnostics.ObservesSteps()) {
          diagnostics.AfterStep(level_solvers, driver.CoveredRegions());
        }
        if (surfel_correction || reflected_correction) {
          int const step = driver.Level(0).Step();
          int const metrics_interval = diagnostics.MetricsInterval();
          if (metrics_interval > 0 &&
              (step == 1 || step % metrics_interval == 0)) {
            print_ibm_mass("LBM_IBM_FLUID_MASS");
          }
          if (load_interval > 0 && step % load_interval == 0) {
            auto const local_force =
                reflected_correction
                    ? reflected_correction->AccumulatedLocalBodyImpulse()
                    : surfel_correction->AccumulatedLocalBodyImpulse();
            auto const local_torque =
                reflected_correction
                    ? reflected_correction->AccumulatedLocalBodyTorqueImpulse()
                    : surfel_correction->AccumulatedLocalBodyTorqueImpulse();
            double loads[6]{local_force[0],  local_force[1],  local_force[2],
                            local_torque[0], local_torque[1], local_torque[2]};
            amrex::ParallelDescriptor::ReduceRealSum(loads, 6);
            for (double& load : loads) {
              load /= driver.Level(0).TimeStep();
            }
            amrex::Print() << std::setprecision(17)
                           << "LBM_IBM_LOAD step=" << step
                           << " force=" << loads[0] << ',' << loads[1] << ','
                           << loads[2] << " torque=" << loads[3] << ','
                           << loads[4] << ',' << loads[5] << '\n';
          }
          if (reflected_correction) {
            reflected_correction->ResetAccumulatedLoad();
          } else {
            surfel_correction->ResetAccumulatedLoad();
          }
          set_collect_loads(load_interval > 0 &&
                            step % load_interval == load_interval - 1);
        }
      },
      reflected_correction
          ? static_cast<PopulationStepCorrection*>(reflected_correction.get())
          : static_cast<PopulationStepCorrection*>(surfel_correction.get()),
      [&](RefinedDriver const& initialized) {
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
  diagnostics.Finish(level_solvers, driver.CoveredRegions());
  if (surfel_correction || reflected_correction) {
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
