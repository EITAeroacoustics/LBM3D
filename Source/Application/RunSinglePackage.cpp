#include "RunSinglePackage.H"

#include "CaseMapping.H"
#include "Checkpoint.H"
#include "PackageInitialState.H"
#include "RunDiagnostics.H"
#include "SolverInput.H"
#include "SurfelSurfaceDensity.H"

#include <CasePackage.H>
#include <Driver.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <functional>
#include <iomanip>
#include <optional>
#include <string>
#include <utility>

namespace lbm3d {

input::RunResult RunSinglePackage(std::string const& directory,
                                  LoadedCasePackage const& package,
                                  MappingOptions const& mapping_options,
                                  SolverParameters const& parameters,
                                  bool protect_probe_files) {
  CaseMapper mapper(mapping_options);
  GridLayout layout{package.boxes, mapper.SelectLevel(directory, package, 0)};
  auto geometry = CaseGeometry(package);
  // Probe diagnostics retain solver-state references during a run.
  std::optional<Driver> driver_storage;
  RunDiagnostics diagnostics(geometry);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      ReadSurfelSurfaceDensityPath().empty(),
      "lbm3d.surfel_density_path requires a refined Surfel case package.");
  auto definition = MakePackageCaseDefinition(package, directory, 0, layout);
  diagnostics.ValidateTimingRun(parameters);
  Checkpoint checkpoint(directory, package, parameters, diagnostics.Timing());
  checkpoint.Configure(definition, 0);
  Driver& driver = driver_storage.emplace(parameters, std::move(definition),
                                          geometry, std::move(layout));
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
  amrex::Print() << " sponge_mode="
                 << (package.sponge_layout.boxes.empty() ? "none"
                                                         : "precomputed");
  if (!package.sponge_layout.boxes.empty()) {
    amrex::Print() << " sparse_cells=" << package.sponge_layout.boxes.numPts()
                   << " sponge_overlap=rss_local_max_cap";
  }
  amrex::Print() << " metrics_interval=" << diagnostics.MetricsInterval()
                 << " field_summary=" << diagnostics.FieldSummary()
                 << " timing=" << diagnostics.Timing() << '\n';
  std::function<void(LBM3D const&)> observe_step;
  if (diagnostics.ObservesSteps() || checkpoint.Periodic() ||
      diagnostics.SeriesEnabled()) {
    observe_step = [&](LBM3D const& solver) {
      if (diagnostics.ObservesSteps())
        diagnostics.AfterStep(solver);
      if (diagnostics.FrameDue(solver.Step()))
        diagnostics.WriteFrame({&solver}, {});
      if (checkpoint.Periodic())
        checkpoint.Save({&solver}, diagnostics);
    };
  }
  driver.Run(observe_step, nullptr, [&](LBM3D const& initialized) {
    diagnostics.ConfigureProbeSeries({&initialized}, protect_probe_files);
    if (diagnostics.SeriesEnabled())
      diagnostics.WriteFrame({&initialized}, {});
  });
  auto const& solver = driver.Solver();
  checkpoint.Save({&solver}, diagnostics, true);
  diagnostics.Finish(solver);
  if (diagnostics.FrameDue(solver.Step(), true))
    diagnostics.WriteFrame({&solver}, {});
  diagnostics.PublishFrames();
  amrex::Print() << "LBM_PRECISION real_bytes=" << sizeof(amrex::Real) << '\n';
  amrex::Print() << "CASE PACKAGE completed step=" << driver.Solver().Step()
                 << " time=" << driver.Solver().Time() << '\n';
  return {solver.Step(), solver.Time(),
          StopReason(parameters, solver.Step(), solver.Time())};
}

} // namespace lbm3d
