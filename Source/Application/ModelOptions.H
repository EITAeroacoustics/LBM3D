#ifndef LBM3D_MODEL_OPTIONS_H_
#define LBM3D_MODEL_OPTIONS_H_

#include <PhysicsParameters.H>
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

enum class WallModel { Resolved, Spalding };

// Preserve which value failed validation. Only the user input adapter knows
// the corresponding file, line number and original spelling.
struct ModelInputError : std::invalid_argument {
  enum class Field {
    Turbulence,
    Coefficient,
    Wall,
    Layer,
    Width,
    Kappa,
    Reflection,
    Intercept
  };
  ModelInputError(Field source, char const* message)
      : std::invalid_argument(message), field(source) {}
  Field field;
};

struct ModelOptions {
  // An explicit Smagorinsky Cs=0 still has its own restart identity.
  std::optional<double> smagorinsky_cs;
  WallModel wall = WallModel::Resolved;
  int spalding_layer = 0;
  static constexpr int default_layer = 1;
  static constexpr double default_width =
      RelaxationParameters{}.filter_width_ratio;
  double filter_width_ratio = default_width;
  WallLawParameters law{};
  WallReflection reflection = WallReflection::SameCell;

  static ModelOptions Parse(std::string_view turbulence,
                            std::optional<double> cs, std::string_view wall,
                            std::optional<int> layer,
                            std::optional<double> ratio = {},
                            std::optional<double> kappa = {},
                            std::optional<double> intercept = {},
                            std::optional<std::string_view> reflection = {}) {
    using Field = ModelInputError::Field;
    if (reflection &&
        (wall != "spalding" ||
         (*reflection != "same_cell" && *reflection != "shifted_centered")))
      throw ModelInputError(Field::Reflection,
                            "wall.reflection requires wall.model=spalding and "
                            "same_cell or shifted_centered");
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
    if (coefficient < 0 || !std::isfinite(coefficient) ||
        (!ratio && !RelaxationParameters{coefficient}.Valid()))
      throw ModelInputError(Field::Coefficient,
                            "turbulence.cs must be finite, nonnegative and "
                            "have a representable coefficient.");
    if (wall == "eb_spalding")
      throw ModelInputError(Field::Wall,
                            "eb_spalding is excluded from the LES baseline");
    if (wall != "resolved" && wall != "spalding")
      throw ModelInputError(Field::Wall,
                            "wall.model: expected resolved or spalding");
    if (wall != "spalding" && layer)
      throw ModelInputError(Field::Layer,
                            "Only a planar wall accepts wall.sample_layer.");
    double const width = ratio.value_or(default_width);
    if ((ratio && !cs) || !RelaxationParameters{coefficient, width}.Valid())
      throw ModelInputError(
          Field::Width,
          "turbulence.filter_width_ratio requires smagorinsky, positive width "
          "and representable effective Cs squared and 18 times its square");
    if (wall == "resolved") {
      if (kappa || intercept)
        throw ModelInputError(
            kappa ? Field::Kappa : Field::Intercept,
            "wall.kappa and wall.intercept require a Spalding wall");
      return {cs, WallModel::Resolved, 0, width};
    }
    WallLawParameters law;
    if (kappa)
      law.kappa = *kappa;
    if (intercept)
      law.intercept = *intercept;
    if (!law.Valid())
      throw ModelInputError(!intercept || !(law.kappa > 0) ||
                                    !std::isfinite(law.kappa)
                                ? Field::Kappa
                                : Field::Intercept,
                            "wall.kappa must be positive and wall.intercept "
                            "must yield a representable exponential and slope");
    if (!cs)
      throw ModelInputError(Field::Wall, "wall.model requires smagorinsky");
    if (*cs == 0)
      throw ModelInputError(Field::Coefficient,
                            "Wall functions require positive turbulence.cs.");
    if (layer && *layer < 1)
      throw ModelInputError(
          Field::Layer,
          "wall.model=spalding requires a positive wall.sample_layer.");
    return {cs,
            WallModel::Spalding,
            layer.value_or(default_layer),
            width,
            law,
            reflection == "shifted_centered" ? WallReflection::ShiftedCentered
                                             : WallReflection::SameCell};
  }

  // Resolved host policy. Keep the optional Cs separately for checkpoint
  // identity.
  PhysicsParameters Parameters() const;
  // Check every level even when no preflight report is requested.
  void ValidatePackage(LoadedCasePackage const& package, double nu,
                       std::ostream* report) const;
  void AppendIdentity(std::ostream& out) const;
};

void ReadModelOptions(input::OptionReader& options);

} // namespace lbm3d
#endif
