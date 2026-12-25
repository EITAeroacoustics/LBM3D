#include <InputSession.H>
#include <AMReX.H>
#include <AMReX_ParmParse.H>
#include <string_view>

namespace lbm3d::input {
InputSession::InputSession(int& argc, char**& argv, Stage stage,
                           ReadOptions extra,
                           CheckRestartLocation check_restart_location) {
  // Only the build-tree contract runner accepts direct AMReX fixtures.
  // Mixed tests can still exercise the exact production configuration reader.
  std::string_view const mode = argc > 1 ? argv[1] : "";
  if (mode != "--config" && mode != "--check-config") {
    amrex::Initialize(argc, argv);
    if (stage == Stage::Preprocess) {
      auto pp = amrex::ParmParse("test");
      if (pp.contains("sdf_directory") || pp.contains("sdf_quadrature"))
        amrex::Abort("EB2 only. Remove obsolete distance probe options.");
    }
    return;
  }
  Configure(argc, argv, stage, extra, check_restart_location);
}
} // namespace lbm3d::input
