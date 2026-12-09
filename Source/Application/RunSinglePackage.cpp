#include "RunSinglePackage.H"

#include "PackageInitialState.H"
#include "RunDiagnostics.H"
#include "SolverInput.H"

#include <CasePackage.H>
#include <Driver.H>

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <functional>
#include <iomanip>
#include <string>
#include <utility>

namespace lbm3d {

void RunSinglePackage(std::string const& directory,
                      LoadedCasePackage const& package, bool mapping_detail) {
  GridLayout layout{package.boxes, SelectCaseMapping(package, mapping_detail)};
  auto geometry = CaseGeometry(package);
  SpongeInputMode const sponge_mode =
      !package.sponge_layout.boxes.empty()
          ? SpongeInputMode::Precomputed
          : (package.boundary.inlet_sponge_width_cells > 0 ||
                     package.boundary.outlet_sponge_width_cells > 0
                 ? SpongeInputMode::LegacyWidths
                 : SpongeInputMode::None);
  auto parameters = ReadSolverParameters(sponge_mode);
  RunDiagnostics diagnostics(geometry);
  auto definition = MakePackageCaseDefinition(package, directory, 0, layout);
  diagnostics.ValidateTimingRun(parameters, 0);
  Driver driver(parameters, std::move(definition), geometry, std::move(layout));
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
                 << " tau=" << driver.Solver().RelaxationTime();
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
  amrex::Print() << " metrics_interval=" << diagnostics.MetricsInterval()
                 << " field_summary=" << diagnostics.FieldSummary()
                 << " timing=" << diagnostics.Timing() << '\n';
  std::function<void(LBM3D const&)> observe_step;
  if (diagnostics.ObservesSteps()) {
    observe_step = [&](LBM3D const& solver) { diagnostics.AfterStep(solver); };
  }
  driver.Run(observe_step);
  auto const& solver = driver.Solver();
  diagnostics.Finish(solver);
  amrex::Print() << "LBM_PRECISION real_bytes=" << sizeof(amrex::Real) << '\n';
  amrex::Print() << "CASE PACKAGE completed step=" << driver.Solver().Step()
                 << " time=" << driver.Solver().Time() << '\n';
}

} // namespace lbm3d
