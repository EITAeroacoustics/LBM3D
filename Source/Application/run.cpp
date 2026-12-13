#include "RunRefinedPackage.H"
#include "RunSinglePackage.H"
#include "CaseMapping.H"
#include "Checkpoint.H"
#include "SolverInput.H"
#include <SolverParameters.H>

#include "RunDiagnostics.H"
#include "SurfelSurfaceDensity.H"
#include <CasePackage.H>
#include <InputSession.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>

#include <cstdlib>
#include <exception>
#include <iomanip>
#include <sstream>
#include <string>
#include <stdexcept>

namespace {
char const* BoundaryName(lbm3d::BoundaryCondition boundary) {
  using lbm3d::BoundaryCondition;
  switch (boundary) {
  case BoundaryCondition::Periodic:
    return "periodic";
  case BoundaryCondition::NoSlipWall:
    return "no_slip_wall";
  case BoundaryCondition::Symmetry:
    return "symmetry";
  case BoundaryCondition::VelocityInlet:
    return "velocity_inlet";
  case BoundaryCondition::DensityOutlet:
    return "density_outlet";
  case BoundaryCondition::FarField:
    return "far_field";
  }
  throw std::runtime_error("unknown package boundary");
}
} // namespace

int main(int argc, char* argv[]) {
  lbm3d::input::InputSession session(argc, argv, lbm3d::input::Stage::Solve);
  std::string directory;
  try {
    amrex::ParmParse package_pp("package");
    package_pp.get("path", directory);
    bool mapping_detail = false;
    package_pp.query("mapping_detail", mapping_detail);
    auto package = lbm3d::ReadCasePackage(directory);
    if (session.Enabled()) {
      auto const geometry = lbm3d::LevelGeometry(package, 0);
      std::ostringstream summary;
      summary << std::setprecision(17) << "# package=" << package.version
              << " levels=" << lbm3d::LevelCount(package)
              << " cells=" << geometry.Domain().length()
              << " spacing=" << geometry.CellSize(0);
      summary << " blocks=" << package.boxes.size()
              << " units=" << package.units;
      for (int axis = 0; axis < 3; ++axis)
        summary << " " << "xyz"[axis] << "="
                << BoundaryName(package.boundary.lo[axis]) << "/"
                << BoundaryName(package.boundary.hi[axis]);
      if (lbm3d::HasOpenBoundary(package.boundary)) {
        auto const& velocity = package.boundary.reference_velocity;
        summary << " reference_density=" << package.boundary.reference_density
                << " reference_velocity=(" << velocity[0] << "," << velocity[1]
                << "," << velocity[2] << ")";
      }
      session.Report(summary.str());
      amrex::ParmParse ibm("ibm");
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          !ibm.contains("load_interval") || package.has_surfels,
          "loads.interval_steps requires a fixed STL package.");
      if (mapping_detail) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            package.refined_levels.empty() && !std::getenv("LBM_FIELD_FIFO"),
            "T16 requires one level and no LBM_FIELD_FIFO.");
      }
      if (session.CheckOnly()) {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            lbm3d::ReadSurfelSurfaceDensityPath().empty() ||
                (package.has_surfels && lbm3d::LevelCount(package) > 1),
            "Surface density requires a refined Surfel case package.");
        lbm3d::RunDiagnostics diagnostics(
            lbm3d::LevelGeometry(package, lbm3d::LevelCount(package) - 1));
        diagnostics.ValidateProbeInputs(geometry);
        if (lbm3d::LevelCount(package) > 1)
          diagnostics.ValidateRefinedOptions();
        auto parameters = lbm3d::ReadSolverParameters();
        diagnostics.ValidateTimingRun(parameters);
        lbm3d::Checkpoint checkpoint(directory, package, parameters,
                                     diagnostics.Timing());
        for (int level = 0; level < lbm3d::LevelCount(package); ++level)
          lbm3d::SelectLevelMapping(package, level, false);
        session.Report("# CONFIG_OK solve");
      }
    }
    if (!session.CheckOnly()) {
      auto const result =
          package.refined_levels.empty()
              ? lbm3d::RunSinglePackage(directory, package, mapping_detail,
                                        session.Enabled())
              : lbm3d::RunRefinedPackage(directory, package, mapping_detail,
                                         session.Enabled());
      session.Finish(result);
    }
  } catch (std::exception const& error) {
    amrex::Abort(
        "LBM3D rank " + std::to_string(amrex::ParallelDescriptor::MyProc()) +
        " failed while running package '" + directory + "': " + error.what() +
        " Check the preceding rank log and package inputs.");
  }
  amrex::Finalize();
  return 0;
}
