#ifndef LBM3D_MODEL_OPTIONS_H_
#define LBM3D_MODEL_OPTIONS_H_

#include <cmath>
#include <iosfwd>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace lbm3d {
namespace input {
class OptionReader;
} // namespace input
struct LoadedCasePackage;

enum class WallModel { Resolved, Spalding, EbSpalding };

// Preserve which value failed validation. Only the user input adapter knows
// the corresponding file, line number and original spelling.
struct ModelInputError : std::invalid_argument {
  enum class Field { Turbulence, Coefficient, Wall, Layer };
  ModelInputError(Field source, char const* message)
      : std::invalid_argument(message), field(source) {}
  Field field;
};

struct ModelOptions {
  // An explicit Smagorinsky Cs=0 still has its own restart identity.
  std::optional<double> smagorinsky_cs;
  WallModel wall = WallModel::Resolved;
  int spalding_layer = 0;

  static ModelOptions Parse(std::string_view turbulence,
                            std::optional<double> cs, std::string_view wall,
                            std::optional<int> layer) {
    using Field = ModelInputError::Field;
    if (turbulence != "laminar" && turbulence != "smagorinsky")
      throw ModelInputError(
          Field::Turbulence,
          "turbulence.model: expected laminar or smagorinsky");
    if (turbulence == "smagorinsky" && !cs)
      throw ModelInputError(
          Field::Turbulence,
          "turbulence.model=smagorinsky requires turbulence.cs");
    if (turbulence == "laminar" && cs)
      throw ModelInputError(Field::Coefficient,
                            "Expected laminar without turbulence.cs or "
                            "smagorinsky with turbulence.cs.");
    double const coefficient = cs.value_or(0.0);
    if (coefficient < 0 || !std::isfinite(18.0 * coefficient * coefficient))
      throw ModelInputError(Field::Coefficient,
                            "turbulence.cs must be finite, nonnegative and "
                            "have a representable coefficient.");
    if (wall != "resolved" && wall != "spalding" && wall != "eb_spalding")
      throw ModelInputError(Field::Wall, "wall.model: expected resolved, "
                                         "spalding or eb_spalding");
    if (wall != "spalding" && layer)
      throw ModelInputError(Field::Layer,
                            "Only a planar wall accepts wall.sample_layer.");
    if (wall == "resolved")
      return {cs, WallModel::Resolved, 0};
    if (!cs)
      throw ModelInputError(Field::Wall, "wall.model requires smagorinsky");
    if (*cs == 0)
      throw ModelInputError(Field::Coefficient,
                            "Wall functions require positive turbulence.cs.");
    if (wall == "eb_spalding")
      return {cs, WallModel::EbSpalding, 0};
    if (layer && *layer < 1)
      throw ModelInputError(
          Field::Layer,
          "wall.model=spalding requires a positive wall.sample_layer.");
    return {cs, WallModel::Spalding, layer.value_or(1)};
  }

  void ValidatePackage(LoadedCasePackage const& package) const;
  void AppendIdentity(std::ostream& out) const;
};

void ReadModelOptions(input::OptionReader& options);

} // namespace lbm3d
#endif
