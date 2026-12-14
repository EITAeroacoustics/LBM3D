#include "SolverInput.H"

#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <cmath>
#include <string>

namespace lbm3d {

SolverInput ReadSolverInput() {
  amrex::Real nu;
  amrex::ParmParse("physics").get("nu", nu);
  SolverParameters parameters{nu};
  amrex::ParmParse turbulence("turbulence");
  std::string model = "laminar";
  turbulence.query("model", model);
  std::string wall = "resolved";
  amrex::ParmParse wall_pp("wall");
  wall_pp.query("model", wall);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      (wall == "resolved" && !wall_pp.contains("sample_layer")) ||
          (wall == "spalding" && model == "smagorinsky") ||
          (wall == "eb_spalding" && model == "smagorinsky" &&
           !wall_pp.contains("sample_layer")),
      "wall.model must be resolved, spalding or eb_spalding. Wall functions "
      "require Smagorinsky. Only a planar wall accepts wall.sample_layer.");
  if (model == "smagorinsky") {
    amrex::Real cs;
    turbulence.get("cs", cs);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        cs >= 0 && std::isfinite(18.0 * cs * cs),
        "turbulence.cs must be finite, nonnegative and have a representable "
        "coefficient.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        wall != "eb_spalding" || cs > 0.,
        "wall.model=eb_spalding requires positive turbulence.cs.");
    parameters.smagorinsky_cs = cs;
    if (wall == "spalding") {
      parameters.spalding_layer = 1;
      wall_pp.query("sample_layer", parameters.spalding_layer);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          cs > 0 && parameters.spalding_layer >= 1,
          "wall.model=spalding requires positive turbulence.cs and "
          "a positive wall.sample_layer.");
    }
    amrex::Print() << "TURBULENCE model=smagorinsky cs=" << cs
                   << " wall=" << wall << "\n";
    if (parameters.spalding_layer)
      amrex::Print() << "SPALDING kappa=0.4 B=5.5 sample_layer="
                     << parameters.spalding_layer << "\n";
  } else {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(model == "laminar" &&
                                         !turbulence.contains("cs"),
                                     "Expected laminar without turbulence.cs "
                                     "or smagorinsky with turbulence.cs.");
  }
  amrex::ParmParse pp;
  int max_step;
  if (pp.query("max_step", max_step)) {
    parameters.max_step = max_step;
  }
  amrex::Real stop_time;
  if (pp.query("stop_time", stop_time)) {
    parameters.stop_time = stop_time;
  }
  amrex::ParmParse lbm_pp("lbm3d");
  lbm_pp.query("wall_time_limit_s", parameters.wall_time_limit_s);
  lbm_pp.query("progress_interval", parameters.progress_interval);
  return {parameters, wall == "eb_spalding" ? WallModel::EbSpalding
                      : wall == "spalding"  ? WallModel::Spalding
                                            : WallModel::Resolved};
}

} // namespace lbm3d
