// Explicit owner of the existing three-blade body-frame test. These labels
// describe the sampling input, not a rotating-force or sliding-flow model.
#include "Checkpoint.H"
#include "DiagnosticOptions.H"
#include "ModelOptions.H"
#include "RunPlan.H"
#include <CaseInput.H>
#include <utility>
#include <InputSession.H>
#include <AMReX.H>
#include <AMReX_ParmParse.H>
#include <cstdlib>

int main(int argc, char** argv) {
  using namespace lbm3d;
  input::InputSession session(
      argc, argv, input::Stage::Solve,
      [](input::OptionReader& options) {
        ReadModelOptions(options);
        ReadDiagnosticOptions(options);
      },
      CheckpointPlan::CheckWorkingDirectory);
  try {
    std::string root;
    amrex::ParmParse("package").get("path", root);
    CaseInput source(root);
    auto& package = source.package;
    std::string mode =
        std::getenv("C3_FRAME") ? std::getenv("C3_FRAME") : "relative";
    CaseRegion r;
    r.id = 2;
    r.body = "rotor_2";
    r.field_level = r.motion_level = package.surfel_level;
    r.motion.center = {32., 24., 24.};
    r.SetIncrement(.0625, mode == "changed" ? -.001 : .001,
                   source.geometries.at(r.motion_level).CellSize(0));
    r.facet_identity = package.facet_identity;
    r.support_identity = package.support_identity;
    r.velocity = VelocityFrame::CorrectedRelative;
    if (mode == "absolute")
      r.velocity = VelocityFrame::InertialAbsolute;
    if (mode == "unknown")
      r.velocity = VelocityFrame::Unknown;
    if (mode == "mismatch")
      r.support_identity += "0";
    package.BindHierarchyRegion(r);
    RunPackage(std::move(source), session);
  } catch (std::exception const& e) {
    amrex::Abort(e.what());
  }
  amrex::Finalize();
}
