#include "RunSinglePackage.H"

#include "PackageInitialState.H"
#include "RunDiagnostics.H"
#include "SolverInput.H"
#include "SurfelRunChecks.H"

#include <CasePackage.H>
#include <Driver.H>
#include <PhysicalPopulations.H>
#include <SurfelCorrection.H>
#include <SurfelPackage.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <functional>
#include <iomanip>
#include <memory>
#include <string>
#include <utility>

namespace lbm3d {

void RunSinglePackage(std::string const& directory,
                      LoadedCasePackage const& package, bool mapping_detail) {
  GridLayout layout{package.boxes, SelectCaseMapping(package, mapping_detail)};
  auto geometry = CaseGeometry(package);
  auto parameters = ReadSolverParameters();
  RunDiagnostics diagnostics(geometry);
  std::unique_ptr<ibm::SurfelCorrection> surfel_correction;
  int load_interval = 0;
  if (package.has_surfels) {
    amrex::ParmParse("ibm").query("load_interval", load_interval);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(load_interval >= 0,
                                     "ibm.load_interval must be nonnegative.");
    auto local_surfels =
        ReadSurfelBoxes(directory, layout.boxes, layout.mapping);
    ValidateSurfelSpongeSeparation(local_surfels, geometry.Domain(),
                                   package.boundary.inlet_sponge_width_cells,
                                   package.boundary.outlet_sponge_width_cells,
                                   0);
    surfel_correction = std::make_unique<ibm::SurfelCorrection>(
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
  auto definition = MakePackageCaseDefinition(package, directory, 0, layout);
  diagnostics.ValidateTimingRun(parameters, load_interval);
  Driver driver(parameters, std::move(definition), geometry, mesh_info,
                std::move(layout));
  amrex::Print() << std::setprecision(17) << "LBM_RUN package=" << directory
                 << " version=" << package.version << " units=" << package.units
                 << " ranks=" << amrex::ParallelDescriptor::NProcs()
                 << " boxes=" << package.boxes.size()
                 << " cells=" << geometry.Domain().length(0) << ','
                 << geometry.Domain().length(1) << ','
                 << geometry.Domain().length(2)
                 << " blocking_factor=" << package.blocking_factor[0] << ','
                 << package.blocking_factor[1] << ','
                 << package.blocking_factor[2]
                 << " max_grid_size=" << package.max_grid_size[0] << ','
                 << package.max_grid_size[1] << ',' << package.max_grid_size[2]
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
  if (surfel_correction) {
    surfel_correction->SetCollectLoads(load_interval == 1);
  }
  std::function<void(LBM3D const&)> observe_step;
  if (diagnostics.ObservesSteps() || load_interval > 0) {
    observe_step = [&](LBM3D const& solver) {
      if (diagnostics.ObservesSteps()) {
        diagnostics.AfterStep(solver);
      }
      if (load_interval > 0) {
        int const step = solver.Step();
        if (step % load_interval == 0) {
          auto const local_force = surfel_correction->LocalBodyImpulse();
          auto const local_torque = surfel_correction->LocalBodyTorqueImpulse();
          ReduceAndPrintIbmLoad(step, solver.TimeStep(), local_force,
                                local_torque);
        }
        surfel_correction->SetCollectLoads(step % load_interval ==
                                           load_interval - 1);
      }
    };
  }
  driver.Run(observe_step, surfel_correction.get());
  auto const& solver = driver.Solver();
  diagnostics.Finish(solver);
  if (surfel_correction) {
    double const fluid_mass =
        solver.TotalMass() -
        surfel_correction->MissingFluidMass(
            solver.DistributionState(), solver.MakePhysicalPopulationReader());
    amrex::Print() << std::setprecision(17)
                   << "LBM_IBM_MASS step=" << solver.Step()
                   << " fluid_volume=" << surfel_correction->FluidVolume()
                   << " fluid_mass=" << fluid_mass << '\n';
  }
  amrex::Print() << "LBM_PRECISION real_bytes=" << sizeof(amrex::Real) << '\n';
  amrex::Print() << "CASE PACKAGE completed step=" << driver.Solver().Step()
                 << " time=" << driver.Solver().Time() << '\n';
}

} // namespace lbm3d
