#include "SolverInput.H"

#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <optional>
#include <string>

namespace lbm3d {

SolverInput ReadSolverInput() {
  amrex::Real nu;
  amrex::ParmParse("physics").get("nu", nu);
  SolverParameters parameters{nu};
  amrex::ParmParse turbulence("turbulence");
  amrex::ParmParse wall("wall");
  std::string model_name = "laminar";
  std::string wall_name = "resolved";
  turbulence.query("model", model_name);
  wall.query("model", wall_name);
  std::optional<double> cs;
  std::optional<int> layer;
  if (turbulence.contains("cs"))
    turbulence.get("cs", cs.emplace());
  if (wall.contains("sample_layer"))
    wall.get("sample_layer", layer.emplace());
  auto const model = ModelOptions::Parse(model_name, cs, wall_name, layer);
  parameters.smagorinsky_cs = model.smagorinsky_cs;
  parameters.spalding_layer = model.spalding_layer;
  if (model.smagorinsky_cs) {
    amrex::Print() << "TURBULENCE model=smagorinsky cs="
                   << *model.smagorinsky_cs << " wall=" << wall_name << "\n";
    if (model.spalding_layer)
      amrex::Print() << "SPALDING kappa=0.4 B=5.5 sample_layer="
                     << model.spalding_layer << "\n";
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
  return {parameters, model.wall};
}

} // namespace lbm3d
