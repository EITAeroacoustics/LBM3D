#include "ModelOptions.H"

#include <CaseInput.H>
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
  EbWallInput eb;
  if (options.Has("wall.law"))
    eb.law = options.Read("wall.law", "wall.law").words.front();
  eb.height = number("wall.sample_height_over_h");
  eb.kappa = number("wall.spalding.kappa");
  eb.intercept = number("wall.spalding.intercept");
  eb.pge_kappa = number("wall.pge.kappa");
  eb.pge_intercept = number("wall.pge.intercept");
  try {
    auto const model = ModelOptions::Parse(
        turbulence.words.front(), cs, wall.words.front(), layer,
        number("turbulence.filter_width_ratio"), number("wall.kappa"),
        number("wall.intercept"), reflection, eb);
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
    if (model.wall == WallModel::EbWmles) {
      auto const& e = model.eb;
      if (!eb.law)
        options.Read("wall.law", {}, 1, {"spalding"});
      record_default("wall.sample_height_over_h", e.height);
      record_default("wall.spalding.kappa", e.inner.kappa);
      record_default("wall.spalding.intercept", e.inner.intercept);
      if (e.pge) {
        record_default("wall.pge.kappa", e.logarithmic.kappa);
        record_default("wall.pge.intercept", e.logarithmic.intercept);
      }
    }
    if (model.wall == WallModel::Spalding) {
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
    case Field::EbLaw:
      options.Entries().at("wall.law").Fail(error.what());
    case Field::EbHeight:
      options.Entries().at("wall.sample_height_over_h").Fail(error.what());
    case Field::EbKappa:
      options.Entries().at("wall.spalding.kappa").Fail(error.what());
    case Field::EbIntercept:
      options.Entries().at("wall.spalding.intercept").Fail(error.what());
    case Field::PgeKappa:
      options.Entries().at("wall.pge.kappa").Fail(error.what());
    case Field::PgeIntercept:
      options.Entries().at("wall.pge.intercept").Fail(error.what());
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

std::string OpenBoundaryIdentity(CaseInput const& source, bool legacy) {
  bool inlet = false, outlet = false;
  for (int face = 0; face < 6; ++face) {
    auto const condition = source.package.boundary.Face(face);
    inlet |= condition == BoundaryCondition::VelocityInlet;
    outlet |= condition == BoundaryCondition::DensityOutlet;
  }
  std::string identity;
  if (inlet)
    identity +=
        legacy ? " inlet=regularized_v1" : " inlet=local_regularized_velocity";
  if (outlet)
    identity +=
        legacy ? " outlet=moment_v2" : " outlet=moment_corrected_pressure";
  return identity;
}

void ModelOptions::ValidatePackage(CaseInput const& source, double nu,
                                   std::ostream* report) const {
  auto const& package = source.package;
  // Use the checkpoint formatter. Emit
  // before restart validation so a rejected configuration is still comparable.
  if (report) {
    *report << std::setprecision(17) << "# model_identity nu=" << nu
            << OpenBoundaryIdentity(source);
    AppendIdentity(*report, !package.sponge_layout.boxes.empty());
  }
  for (int level = 0; level < LevelCount(package); ++level) {
    auto const& geometry = source.geometries[level];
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
  if (wall == WallModel::Spalding && !package.sponge_layout.boxes.empty())
    throw std::invalid_argument(
        "Planar Spalding walls require a sponge-free level.");
  if (wall == WallModel::EbWmles) {
    if (!package.has_surfels || LevelCount(package) < 2 ||
        package.bodies.size() > 1 || !BodyForceZero(package.uniform_body_force))
      throw std::invalid_argument(
          "wall.model=eb_wmles requires refined stationary EB2 geometry, a "
          "single body and zero body force.");
    if (!eb.Valid())
      throw std::invalid_argument("Invalid EB2 wall parameters.");
  }
  if (wall == WallModel::Spalding &&
      (package.has_surfels || LevelCount(package) != 1 ||
       !ChannelWallValid(package.boundary,
                         source.geometries.front().Domain().length(1),
                         spalding_layer)))
    throw std::invalid_argument(
        "wall.model=spalding requires one planar channel with periodic x/z "
        "and paired y walls, ny >= 2*wall.sample_layer.");
}

// Explicitly identify every active parameter, including default values.
void ModelOptions::AppendIdentity(std::ostream& out, bool has_sponge) const {
  if (!smagorinsky_cs) {
    out << " turbulence=laminar wall=resolved";
    return;
  }
  auto const precision = out.precision();
  out << std::setprecision(17) << " smagorinsky=v1 cs=" << *smagorinsky_cs
      << " closure=v1 filter_width_ratio=" << filter_width_ratio << " wall=";
  if (wall == WallModel::Spalding) {
    out << "spalding=v1 kappa=" << law.kappa
        << " B=" << (law.intercept == 0 ? 0.0 : law.intercept)
        << " sample=old_center layer=" << spalding_layer << " reflection="
        << (reflection == WallReflection::ShiftedCentered
                ? "shifted_centered_v1"
                : "same_cell_v1");
  } else if (wall == WallModel::EbWmles) {
    out << "eb_wmles=v1 geometry=eb2_v25 reconstruction=j_v1 "
           "sample=connected_v1 height="
        << eb.height << " law=" << (eb.pge ? "pge" : "spalding")
        << " inner_kappa=" << eb.inner.kappa
        << " inner_B=" << (eb.inner.intercept == 0. ? 0. : eb.inner.intercept);
    if (eb.pge)
      out << " pge_kappa=" << eb.logarithmic.kappa << " pge_B="
          << (eb.logarithmic.intercept == 0. ? 0. : eb.logarithmic.intercept)
          << " yplus=5,35";
  } else
    out << "resolved";
  if (*smagorinsky_cs > 0 && has_sponge)
    out << " type_ii_tau=positive_molecular_v1";
  out.precision(precision);
}

} // namespace lbm3d
