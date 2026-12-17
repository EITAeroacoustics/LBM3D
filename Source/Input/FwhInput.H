#ifndef LBM3D_FWH_INPUT_H_
#define LBM3D_FWH_INPUT_H_

#include "UserInput.H"
#include <array>
#include <cstdint>
#include <optional>

namespace lbm3d::input {

enum class FwhShape { Box, Cylinder, Sphere, Implicit };

struct FwhSurface {
  std::string name;
  FwhShape shape{};
  bool half_cell = false;
  bool search_explicit = false;
  std::array<double, 3> lower{}, upper{}, center{};
  int axis = 0;
  double radius = 0., length = 0.;
  std::string expression;
};

std::vector<FwhGroup> ParseFwhGroups(std::string const& path,
                                     std::string const& text);

struct FwhPreprocessInput {
  Configuration base;
  std::vector<FwhSurface> surfaces;
};

// Keep the typed geometry separate from the AMReX parameter table.
FwhPreprocessInput ParseFwhPreprocess(std::string const& path,
                                      std::string const& text);
} // namespace lbm3d::input
#endif
