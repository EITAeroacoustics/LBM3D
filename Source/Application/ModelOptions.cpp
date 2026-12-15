#include "ModelOptions.H"

#include <CasePackage.H>
#include <LBM3D.H>
#include <UserInput.H>

#include <ostream>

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
  input::Entry const* sample = nullptr;
  std::optional<int> layer;
  if (options.Has("wall.sample_layer") || wall.words.front() == "spalding") {
    sample = &options.Read("wall.sample_layer", "wall.sample_layer", 1, {"1"});
    layer = sample->NumberAt<int>();
  }
  try {
    auto const model = ModelOptions::Parse(turbulence.words.front(), cs,
                                           wall.words.front(), layer);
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
    case Field::Layer:
      (sample ? *sample : wall).Fail(error.what());
    }
    throw;
  }
}

void ModelOptions::ValidatePackage(LoadedCasePackage const& package) const {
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
  if (wall == WallModel::EbSpalding &&
      (!package.has_surfels || LevelCount(package) <= 1))
    throw std::invalid_argument(
        "wall.model=eb_spalding requires a refined fixed STL package.");
}

// Keep the V1/V2 checkpoint token order and caller's numerical precision.
void ModelOptions::AppendIdentity(std::ostream& out) const {
  if (!smagorinsky_cs)
    return;
  out << " smagorinsky=v1 cs=" << *smagorinsky_cs << " wall=";
  if (wall == WallModel::Spalding)
    out << LBM3D::Model::planar_wall << spalding_layer;
  else if (wall == WallModel::EbSpalding)
    out << LBM3D::Model::eb_wall;
  else
    out << "resolved";
}

} // namespace lbm3d
