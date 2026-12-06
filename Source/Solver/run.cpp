#include "CasePackage.H"
#include "RunRefinedPackage.H"
#include "RunDiagnostics.H"
#include <SurfelCorrection.H>
#include <SurfelPackage.H>

#include <Driver.H>
#include <InitialStateWriter.H>
#include <SolverInput.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <array>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

void CheckSurfelSpongeSeparation(std::vector<lbm3d::SurfelBoxData> const& boxes,
                                 amrex::Box const& domain, int inlet_width,
                                 int outlet_width) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      inlet_width >= 0 && outlet_width >= 0 &&
          std::int64_t{inlet_width} + outlet_width < domain.length(0),
      "Case sponge widths must be nonnegative and fit the x domain.");
  if (inlet_width == 0 && outlet_width == 0) {
    return;
  }
  int const first_undamped = domain.smallEnd(0) + inlet_width;
  int const last_undamped = domain.bigEnd(0) - outlet_width;
  auto check = [&](std::array<int, 3> const& cell) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        (inlet_width == 0 || cell[0] > first_undamped) &&
            (outlet_width == 0 || cell[0] < last_undamped),
        "Surfel support must be separated from the x sponge by one cell.");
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

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    std::string directory;
    amrex::ParmParse package_pp("package");
    package_pp.get("path", directory);
    bool mapping_detail = false;
    package_pp.query("mapping_detail", mapping_detail);
    auto package = lbm3d::ReadCasePackage(directory);
    if (!package.refined_levels.empty()) {
      lbm3d::RunRefinedPackage(directory, package, mapping_detail);
    } else {
      lbm3d::GridLayout layout{
          package.boxes, lbm3d::SelectCaseMapping(package, mapping_detail)};
      auto geometry = lbm3d::CaseGeometry(package);
      auto parameters = lbm3d::ReadSolverParameters();
      lbm3d::RunDiagnostics diagnostics(geometry);
      std::unique_ptr<lbm3d::ibm::SurfelCorrection> surfel_correction;
      int load_interval = 0;
      if (package.has_surfels) {
        amrex::ParmParse("ibm").query("load_interval", load_interval);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            load_interval >= 0, "ibm.load_interval must be nonnegative.");
        auto local_surfels =
            lbm3d::ReadSurfelBoxes(directory, layout.boxes, layout.mapping);
        CheckSurfelSpongeSeparation(local_surfels, geometry.Domain(),
                                    package.boundary.inlet_sponge_width_cells,
                                    package.boundary.outlet_sponge_width_cells);
        surfel_correction = std::make_unique<lbm3d::ibm::SurfelCorrection>(
            std::move(local_surfels), layout.boxes, layout.mapping, geometry,
            load_interval > 0);
        auto const center = surfel_correction->MomentCenter();
        amrex::Print() << std::setprecision(17)
                       << "LBM_IBM_MOMENT_CENTER x=" << center[0]
                       << " y=" << center[1] << " z=" << center[2] << '\n';
      }
      amrex::AmrInfo mesh_info;
      mesh_info.blocking_factor = {package.blocking_factor};
      mesh_info.max_grid_size = {package.max_grid_size};
      auto initial_macros = std::make_shared<amrex::MultiFab>(
          layout.boxes, layout.mapping, 4, 0,
          amrex::MFInfo().SetArena(amrex::The_Cpu_Arena()));
      lbm3d::ReadInitialMacros(directory, *initial_macros);
      lbm3d::CaseDefinition definition;
      definition.boundary = package.boundary;
      definition.uniform_body_force = package.uniform_body_force;
      definition.initial_condition =
          [initial_macros =
               std::move(initial_macros)](lbm3d::InitialStateWriter& writer) {
            writer.FillFromMacroField(*initial_macros);
          };
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !diagnostics.Timing() || load_interval == 0 ||
              load_interval > lbm3d::RunDiagnostics::timing_end_step,
          "Pure-step timing requires ibm.load_interval=0 or greater than 60.");
      lbm3d::Driver driver(parameters, std::move(definition), geometry,
                           mesh_info, std::move(layout));
      amrex::Print() << std::setprecision(17) << "LBM_RUN package=" << directory
                     << " version=" << package.version
                     << " units=" << package.units
                     << " ranks=" << amrex::ParallelDescriptor::NProcs()
                     << " boxes=" << package.boxes.size()
                     << " cells=" << geometry.Domain().length(0) << ','
                     << geometry.Domain().length(1) << ','
                     << geometry.Domain().length(2)
                     << " blocking_factor=" << package.blocking_factor[0] << ','
                     << package.blocking_factor[1] << ','
                     << package.blocking_factor[2]
                     << " max_grid_size=" << package.max_grid_size[0] << ','
                     << package.max_grid_size[1] << ','
                     << package.max_grid_size[2]
                     << " prob_lo=" << package.prob_lo[0] << ','
                     << package.prob_lo[1] << ',' << package.prob_lo[2]
                     << " prob_hi=" << package.prob_hi[0] << ','
                     << package.prob_hi[1] << ',' << package.prob_hi[2]
                     << " boundary=";
      for (int d = 0; d < 3; ++d) {
        amrex::Print() << static_cast<int>(package.boundary.lo[d]) << ','
                       << static_cast<int>(package.boundary.hi[d])
                       << (d == 2 ? ' ' : ',');
      }
      amrex::Print() << "force=" << package.uniform_body_force.x << ','
                     << package.uniform_body_force.y << ','
                     << package.uniform_body_force.z << " nu=" << parameters.nu
                     << " dt=" << driver.Solver().TimeStep()
                     << " tau=" << driver.Solver().RelaxationTime()
                     << " metrics_interval=" << diagnostics.MetricsInterval()
                     << " field_summary=" << diagnostics.FieldSummary()
                     << " timing=" << diagnostics.Timing() << '\n';
      std::function<void(lbm3d::LBM3D const&)> observe_step;
      if (diagnostics.ObservesSteps() || load_interval > 0) {
        observe_step = [&](lbm3d::LBM3D const& solver) {
          if (diagnostics.ObservesSteps()) {
            diagnostics.AfterStep(solver);
          }
          if (load_interval > 0 && solver.Step() % load_interval == 0) {
            auto const local_force = surfel_correction->LocalBodyImpulse();
            auto const local_torque =
                surfel_correction->LocalBodyTorqueImpulse();
            double loads[6]{local_force[0],  local_force[1],  local_force[2],
                            local_torque[0], local_torque[1], local_torque[2]};
            amrex::ParallelDescriptor::ReduceRealSum(loads, 6);
            for (double& load : loads) {
              load /= solver.TimeStep();
            }
            amrex::Print() << std::setprecision(17)
                           << "LBM_IBM_LOAD step=" << solver.Step()
                           << " force=" << loads[0] << ',' << loads[1] << ','
                           << loads[2] << " torque=" << loads[3] << ','
                           << loads[4] << ',' << loads[5] << '\n';
          }
        };
      }
      driver.Run(observe_step, surfel_correction.get());
      auto const& solver = driver.Solver();
      diagnostics.Finish(solver);
      if (surfel_correction) {
        double cell_volume = 1.0;
        for (int axis = 0; axis < 3; ++axis) {
          cell_volume *= geometry.CellSize(axis);
        }
        double const fluid_mass =
            cell_volume * solver.TotalMass() -
            surfel_correction->MissingFluidMass(
                solver.DistributionState(),
                solver.MakePhysicalPopulationReader(), solver.RelaxationTime());
        amrex::Print() << std::setprecision(17)
                       << "LBM_IBM_MASS step=" << solver.Step()
                       << " fluid_volume=" << surfel_correction->FluidVolume()
                       << " fluid_mass=" << fluid_mass << '\n';
      }
      amrex::Print() << "LBM_PRECISION real_bytes=" << sizeof(amrex::Real)
                     << '\n';
      amrex::Print() << "CASE PACKAGE completed step=" << driver.Solver().Step()
                     << " time=" << driver.Solver().Time() << '\n';
    }
  }
  amrex::Finalize();
  return 0;
}
