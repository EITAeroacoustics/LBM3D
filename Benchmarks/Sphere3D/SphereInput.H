#ifndef LBM3D_SPHERE3D_INPUT_H_
#define LBM3D_SPHERE3D_INPUT_H_

#include <CaseRegistry.H>

namespace sphere3d {
inline void WriteSphereBoundary(lbm3d::input::OptionReader& reader,
                                std::string const& axis,
                                std::string const& value) {
  if (axis == "x")
    reader.Set("sphere.inlet_outlet", {value == "inlet_outlet" ? "1" : "0"});
  else
    reader.Set("sphere.boundary_" + axis, {value});
}

inline lbm3d::preprocess::InitialOptions
ReadInitialOptions(lbm3d::input::OptionReader& options,
                   lbm3d::input::Entry const&, bool) {
  auto const& velocity = options.Read("initial.velocity", "", 3);
  auto const& perturbation =
      options.Read("initial.wake_perturbation_amplitude",
                   "sphere.wake_perturbation_amplitude", 1, {"0"});
  double amplitude = perturbation.NumberAt<double>();
  if (amplitude < 0)
    perturbation.Fail("expected nonnegative amplitude");
  if (amplitude > 0) {
    options.Read("sphere.radius", "sphere.radius").Positive();
    auto const& center = options.Read("sphere.center", "", 3);
    for (int d = 0; d < 3; ++d) {
      center.NumberAt<double>(d);
      std::string const key = std::string("sphere.center_") + "xyz"[d];
      options.Set(key, {center.words[d]});
    }
  }
  return lbm3d::preprocess::VelocityInput{
      .velocity = velocity,
      .velocity_prefix = "sphere.u",
      .reference_density = "sphere.outlet_density",
      .write_boundary = WriteSphereBoundary};
}
} // namespace sphere3d
#endif
