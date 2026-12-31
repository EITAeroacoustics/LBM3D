#include "Checkpoint.H"
#include "DiagnosticOptions.H"
#include "ModelOptions.H"
#include "RunPlan.H"
#include <ArchiveDriver.H>
#include <CaseInput.H>
#include <utility>
#include <InputSession.H>
#include <MpiRuntime.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>

#include <exception>
#include <iomanip>
#include <sstream>
#include <string>
#include <stdexcept>

namespace {
void ReadRunOptions(lbm3d::input::OptionReader& options) {
  lbm3d::ReadModelOptions(options);
  if (!options.Has("run.benchmark"))
    lbm3d::ReadDiagnosticOptions(options);
}

char const* BoundaryName(lbm3d::BoundaryCondition boundary) {
  using lbm3d::BoundaryCondition;
  switch (boundary) {
  case BoundaryCondition::Periodic:
    return "periodic";
  case BoundaryCondition::NoSlipWall:
    return "no_slip_wall";
  case BoundaryCondition::SlipWall:
    return "slip_wall";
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
  if (!lbm3d::input::CheckMpiRuntime())
    return 1;
  lbm3d::input::InputSession session(
      argc, argv, lbm3d::input::Stage::Solve, ReadRunOptions,
      lbm3d::CheckpointPlan::CheckWorkingDirectory);
  std::string directory;
  try {
    auto const driver = lbm3d::case_io::OutputDriver();
    lbm3d::case_io::ValidateDriver(driver);
    if (session.Enabled())
      session.Report(std::string("# default_write_driver=") +
                     lbm3d::case_io::DriverName(driver));
    amrex::ParmParse package_pp("package");
    package_pp.get("path", directory);
    lbm3d::CaseInput source(directory);
    auto const& package = source.package;
    if (session.Enabled()) {
      auto const& geometry = source.geometries.front();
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
      if (package.boundary.per_face) {
        for (int face = 0; face < 6; ++face) {
          auto const type = package.boundary.Face(face);
          auto const& state = package.boundary.states[face];
          summary << "\n# boundary." << "xyz"[face / 2]
                  << (face % 2 ? "_max" : "_min") << " " << BoundaryName(type);
          if (type == lbm3d::BoundaryCondition::DensityOutlet ||
              type == lbm3d::BoundaryCondition::FarField)
            summary << " density=" << state.density;
          if (type == lbm3d::BoundaryCondition::VelocityInlet ||
              type == lbm3d::BoundaryCondition::FarField)
            summary << " velocity=(" << state.velocity[0] << ","
                    << state.velocity[1] << "," << state.velocity[2] << ")";
        }
      } else if (lbm3d::HasOpenBoundary(package.boundary)) {
        auto const& velocity = package.boundary.reference_velocity;
        summary << " reference_density=" << package.boundary.reference_density
                << " reference_velocity=(" << velocity[0] << "," << velocity[1]
                << "," << velocity[2] << ")";
      }
      session.Report(summary.str());
    }
    lbm3d::RunPackage(std::move(source), session);
  } catch (std::exception const& error) {
    amrex::Abort(
        "LBM3D rank " + std::to_string(amrex::ParallelDescriptor::MyProc()) +
        " failed while running package '" + directory + "': " + error.what() +
        " Check the preceding rank log and package inputs.");
  }
  amrex::Finalize();
  return 0;
}
