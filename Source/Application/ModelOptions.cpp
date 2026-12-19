#include "ModelOptions.H"

#include <CasePackage.H>
#include <LBM3D.H>
#include <UserInput.H>

#include <iomanip>
#include <ostream>
#include <sstream>

namespace lbm3d {

void ReadModelOptions(input::OptionReader& options) {
  auto const& turbulence =
      options.Read("turbulence.model", "turbulence.model", 1, {"laminar"});
  input::Entry const* coefficient = nullptr;
  std::optional<double> cs;
  if (options.Has("turbulence.cs") ||
      turbulence.words.front() == "smagorinsky") {
    coefficient = &options.Read("turbulence.cs", "turbulence.cs");
    cs = coefficient->NumberAt<double>();
  }
  auto const& wall = options.Read("wall.model", "wall.model", 1, {"resolved"});
  std::optional<std::string_view> reflection;
  if (options.Has("wall.reflection") || wall.words.front() == "spalding")
    reflection =
        options.Read("wall.reflection", "wall.reflection", 1, {"same_cell"})
            .words.front();
  input::Entry const* sample = nullptr;
  std::optional<int> layer;
  if (options.Has("wall.sample_layer") || wall.words.front() == "spalding") {
    sample = &options.Read("wall.sample_layer", "wall.sample_layer", 1,
                           {std::to_string(ModelOptions::default_layer)});
    layer = sample->NumberAt<int>();
  }
  auto number = [&](char const* key) -> std::optional<double> {
    if (!options.Has(key))
      return {};
    return options.Read(key, key).NumberAt<double>();
  };
  try {
    auto const model = ModelOptions::Parse(
        turbulence.words.front(), cs, wall.words.front(), layer,
        number("turbulence.filter_width_ratio"), number("wall.kappa"),
        number("wall.intercept"), reflection);
    // Record active defaults for replay without forwarding them to ParmParse.
    // The current launch must still identify these values as defaults.
    auto record_default = [&](char const* key, double value) {
      if (!options.Has(key)) {
        std::ostringstream text;
        text << std::setprecision(17) << value;
        options.Read(key, {}, 1, {text.str()});
      }
    };
    if (model.smagorinsky_cs)
      record_default("turbulence.filter_width_ratio", model.filter_width_ratio);
    if (model.wall != WallModel::Resolved) {
      record_default("wall.kappa", model.law.kappa);
      record_default("wall.intercept", model.law.intercept);
    }
    if (options.Has("run.benchmark") &&
        (model.smagorinsky_cs || model.wall != WallModel::Resolved))
      turbulence.Fail(
          "t16 requires turbulence.model=laminar and wall.model=resolved");
  } catch (ModelInputError const& error) {
    using Field = ModelInputError::Field;
    switch (error.field) {
    case Field::Turbulence:
      turbulence.Fail(error.what());
    case Field::Coefficient:
      (coefficient ? *coefficient : turbulence).Fail(error.what());
    case Field::Wall:
      wall.Fail(error.what());
    case Field::Width:
      options.Entries().at("turbulence.filter_width_ratio").Fail(error.what());
    case Field::Kappa:
      options.Entries().at("wall.kappa").Fail(error.what());
    case Field::Intercept:
      options.Entries().at("wall.intercept").Fail(error.what());
    case Field::Reflection:
      options.Entries().at("wall.reflection").Fail(error.what());
    case Field::Layer:
      (sample ? *sample : wall).Fail(error.what());
    }
    throw;
  }
}

PhysicsParameters ModelOptions::Parameters() const {
  PhysicsParameters physics{};
  physics.relaxation = {smagorinsky_cs.value_or(0), filter_width_ratio};
  if (wall == WallModel::Spalding)
    physics.planar_wall = PlanarWallParameters{spalding_layer, law, reflection};
  return physics;
}

void ModelOptions::ValidatePackage(LoadedCasePackage const& package, double nu,
                                   std::ostream* report) const {
  // Use the checkpoint formatter, including its legacy default tokens. Emit
  // before restart validation so a rejected configuration is still comparable.
  if (report) {
    *report << std::setprecision(17) << "# model_identity nu=" << nu;
    AppendIdentity(*report);
    if (!smagorinsky_cs)
      *report << " turbulence=laminar wall=resolved";
  }
  for (int level = 0; level < LevelCount(package); ++level) {
    auto const& geometry = LevelGeometry(package, level);
    auto const tau = LBM3D::CheckedRelaxationTime(nu, geometry);
    if (!report)
      continue;
    auto const h = geometry.CellSize(0);
    *report << "\n# model_level level=" << level << " h=" << h
            << " tau_molecular=" << tau;
    if (smagorinsky_cs)
      *report << " cs_delta_over_h=" << Parameters().relaxation.Coefficient();
    if (wall == WallModel::Spalding)
      *report << " sample_distance=" << (spalding_layer - 0.5) * h;
  }
  if (smagorinsky_cs.value_or(0.0) != 0 && !package.sponge_layout.boxes.empty())
    throw std::invalid_argument(
        "Smagorinsky LES with a Type II sponge is not supported.");
  if (wall == WallModel::Spalding &&
      (package.has_surfels || LevelCount(package) != 1 ||
       !ChannelWallValid(package.boundary,
                         LevelGeometry(package, 0).Domain().length(1),
                         spalding_layer)))
    throw std::invalid_argument(
        "wall.model=spalding requires one planar channel with periodic x/z "
        "and paired y walls, ny >= 2*wall.sample_layer.");
}

// Keep the V1/V2 checkpoint token order and caller's numerical precision.
void ModelOptions::AppendIdentity(std::ostream& out) const {
  if (!smagorinsky_cs)
    return;
  WallLawParameters const defaults{};
  bool const custom = filter_width_ratio != default_width ||
                      law.kappa != defaults.kappa ||
                      law.intercept != defaults.intercept;
  auto const precision = out.precision();
  if (custom)
    out.precision(17);
  out << " smagorinsky=v1 cs=" << *smagorinsky_cs;
  if (custom)
    out << " closure=v1 filter_width_ratio=" << filter_width_ratio;
  out << " wall=";
  if (custom && wall == WallModel::Spalding) {
    out << "spalding=v1 kappa=" << law.kappa
        << " B=" << (law.intercept == 0 ? 0.0 : law.intercept)
        << " sample=old_center layer=" << spalding_layer;
  } else if (wall == WallModel::Spalding)
    out << LBM3D::Model::planar_wall << spalding_layer;
  else
    out << "resolved";
  // Preserve the original identity for the unchanged same-cell route.
  if (reflection == WallReflection::ShiftedCentered)
    out << " reflection=shifted_centered_v1";
  out.precision(precision);
}

} // namespace lbm3d
