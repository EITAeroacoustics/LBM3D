#ifndef LBM3D_PREPROCESS_CASE_H_
#define LBM3D_PREPROCESS_CASE_H_

#include <BodyForce.H>
#include <BoundaryConditions.H>

#include <cstdint>
#include <functional>
#include <optional>

namespace lbm3d {

class InitialMacroWriter;

struct PreprocessCase {
  std::function<void(InitialMacroWriter&)> initial_condition;
  bool requires_stl_surface = false;
  std::optional<std::uint64_t> expected_stl_triangle_count;
  BoundaryConditions boundary;
  BodyForce uniform_body_force;
};

} // namespace lbm3d

#endif
