#include "SolverInput.H"

#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <optional>
#include <iomanip>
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
  std::string reflection_name;
  std::optional<std::string_view> reflection;
  if (wall.query("reflection", reflection_name))
    reflection = reflection_name;
  std::optional<double> cs;
  std::optional<int> layer;
  if (turbulence.contains("cs"))
    turbulence.get("cs", cs.emplace());
  if (wall.contains("sample_layer"))
    wall.get("sample_layer", layer.emplace());
  auto number = [](amrex::ParmParse& pp,
                   char const* key) -> std::optional<double> {
    double value;
    if (pp.query(key, value))
      return value;
    return {};
  };
  auto const ratio = number(turbulence, "filter_width_ratio");
  auto const kappa = number(wall, "kappa");
  auto const intercept = number(wall, "intercept");
  EbWallInput eb;
  std::string law;
  if (wall.query("law", law))
    eb.law = law;
  eb.height = number(wall, "sample_height_over_h");
  eb.kappa = number(wall, "spalding.kappa");
  eb.intercept = number(wall, "spalding.intercept");
  eb.pge_kappa = number(wall, "pge.kappa");
  eb.pge_intercept = number(wall, "pge.intercept");
  if (wall.contains("pge.yplus_begin") || wall.contains("pge.yplus_end"))
    throw std::invalid_argument("PGE transition y+ is fixed at 5 and 35.");
  auto const model =
      ModelOptions::Parse(model_name, cs, wall_name, layer, ratio, kappa,
                          intercept, reflection, eb);
  if (model.smagorinsky_cs) {
    amrex::Print() << "TURBULENCE model=smagorinsky cs="
                   << std::setprecision(17) << *model.smagorinsky_cs
                   << " wall=" << wall_name << "\n";
    amrex::Print() << std::setprecision(17) << "CLOSURE v1 filter_width_ratio="
                   << model.filter_width_ratio
                   << (ratio ? " (input)" : " (default)") << " [h]\n";
    if (model.wall == WallModel::EbWmles) {
      auto const& e = model.eb;
      auto origin = [](auto const& v) { return v ? "(input)" : "(default)"; };
      amrex::Print msg;
      msg << std::setprecision(17)
          << "EB_WMLES geometry=eb2_v24 reconstruction=j_v1 filter=1 "
             "isolate_solid=1 rest_solid=1 law="
          << (e.pge ? "pge" : "spalding") << origin(eb.law)
          << " height=" << e.height << origin(eb.height)
          << " inner_kappa=" << e.inner.kappa << origin(eb.kappa)
          << " inner_B=" << e.inner.intercept << origin(eb.intercept);
      if (e.pge)
        msg << " pge_kappa=" << e.logarithmic.kappa << origin(eb.pge_kappa)
            << " pge_B=" << e.logarithmic.intercept << origin(eb.pge_intercept)
            << " yplus=5,35";
      msg << '\n';
    }
    if (model.wall == WallModel::Spalding) {
      amrex::Print message;
      message << std::setprecision(17) << "SPALDING kappa=" << model.law.kappa
              << (kappa ? " (input)" : " (default)")
              << " B=" << model.law.intercept
              << (intercept ? " (input)" : " (default)")
              << " sample_layer=" << model.spalding_layer << " reflection="
              << (model.reflection == WallReflection::ShiftedCentered
                      ? "shifted_centered"
                      : "same_cell")
              << "\n";
    }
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
  return {parameters, model};
}

} // namespace lbm3d
