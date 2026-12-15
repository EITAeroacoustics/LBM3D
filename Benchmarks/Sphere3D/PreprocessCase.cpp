#include "SphereCase.H"
#include <PreprocessCase.H>

#include <InitialMacroWriter.H>

#include <AMReX.H>
#include <AMReX_ParmParse.H>

#include <array>
#include <cmath>
#include <cstdint>
#include <string>

namespace sphere3d {

lbm3d::PreprocessCase MakePreprocessCase() {
  amrex::ParmParse sphere_pp("sphere");
  double radius = 0.0;
  sphere_pp.query("radius", radius);
  int expected_subdivisions = -1;
  sphere_pp.query("subdivisions", expected_subdivisions);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      expected_subdivisions >= -1 && expected_subdivisions <= 8,
      "sphere.subdivisions, when specified, must be 0..8.");
  lbm3d::MacroscopicState initial{1.0, 0.0, 0.0, 0.0};
  sphere_pp.query("ux", initial.ux);
  sphere_pp.query("uy", initial.uy);
  sphere_pp.query("uz", initial.uz);
  double wake_perturbation_amplitude = 0.0;
  sphere_pp.query("wake_perturbation_amplitude", wake_perturbation_amplitude);
  bool inlet_outlet = false;
  sphere_pp.query("inlet_outlet", inlet_outlet);
  bool side_far_field = false;
  sphere_pp.query("side_far_field", side_far_field);
  bool side_symmetry = false;
  sphere_pp.query("side_symmetry", side_symmetry);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !side_far_field || !side_symmetry,
      "sphere.side_far_field and sphere.side_symmetry cannot both be enabled.");
  double outlet_density = 1.0;
  sphere_pp.query("outlet_density", outlet_density);
  std::array<double, 3> requested_center{};
  std::array<bool, 3> center_given{};
  center_given[0] = sphere_pp.query("center_x", requested_center[0]);
  center_given[1] = sphere_pp.query("center_y", requested_center[1]);
  center_given[2] = sphere_pp.query("center_z", requested_center[2]);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(initial.ux) && std::isfinite(initial.uy) &&
          std::isfinite(initial.uz) &&
          std::isfinite(wake_perturbation_amplitude) &&
          wake_perturbation_amplitude >= 0.0 &&
          (wake_perturbation_amplitude == 0.0 ||
           (std::isfinite(radius) && radius > 0.0)),
      "Sphere initial velocity and wake perturbation must be finite; "
      "a nonzero perturbation requires positive sphere.radius.");

  lbm3d::PreprocessCase preprocess_case;
  preprocess_case.requires_stl_surface = true;
  if (inlet_outlet) {
    preprocess_case.boundary.lo[0] = lbm3d::BoundaryCondition::VelocityInlet;
    preprocess_case.boundary.hi[0] = lbm3d::BoundaryCondition::DensityOutlet;
  }
  bool const explicit_sides =
      sphere_pp.contains("boundary_y") || sphere_pp.contains("boundary_z");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !explicit_sides || (!sphere_pp.contains("side_far_field") &&
                          !sphere_pp.contains("side_symmetry")),
      "Use sphere.boundary_y and boundary_z without legacy side flags.");
  for (int axis = 1; axis < 3; ++axis) {
    std::string type = side_far_field  ? "far_field"
                       : side_symmetry ? "symmetry"
                                       : "periodic";
    if (explicit_sides)
      sphere_pp.get(axis == 1 ? "boundary_y" : "boundary_z", type);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        type == "periodic" || type == "symmetry" || type == "far_field",
        "Sphere sides require periodic, symmetry or far_field.");
    auto const condition =
        type == "periodic"   ? lbm3d::BoundaryCondition::Periodic
        : type == "symmetry" ? lbm3d::BoundaryCondition::Symmetry
                             : lbm3d::BoundaryCondition::FarField;
    preprocess_case.boundary.lo[axis] = condition;
    preprocess_case.boundary.hi[axis] = condition;
  }
  if (lbm3d::HasOpenBoundary(preprocess_case.boundary)) {
    preprocess_case.boundary.reference_velocity = {initial.ux, initial.uy,
                                                   initial.uz};
    preprocess_case.boundary.reference_density = outlet_density;
  }
  preprocess_case.initial_condition = [initial, radius, requested_center,
                                       center_given,
                                       wake_perturbation_amplitude](
                                          lbm3d::InitialMacroWriter& writer) {
    if (wake_perturbation_amplitude == 0.0) {
      writer.Fill([initial](int, int, int) noexcept { return initial; });
      return;
    }
    auto const& geometry = writer.Geom();
    std::array<double, 3> center{};
    std::array<double, 3> lower{};
    std::array<double, 3> cell_size{};
    for (int axis = 0; axis < 3; ++axis) {
      lower[axis] = geometry.ProbLo(axis);
      cell_size[axis] = geometry.CellSize(axis);
      center[axis] =
          center_given[axis]
              ? requested_center[axis]
              : 0.5 * (geometry.ProbLo(axis) + geometry.ProbHi(axis));
    }
    double const inverse_width = 1.0 / (2.0 * radius);
    double const wake_center_x = center[0] + 3.0 * radius;
    // A localized yz streamfunction gives a divergence-free transverse seed.
    writer.Fill([=](int i, int j, int k) noexcept {
      double const x =
          (lower[0] + (i + 0.5) * cell_size[0] - wake_center_x) * inverse_width;
      double const y =
          (lower[1] + (j + 0.5) * cell_size[1] - center[1]) * inverse_width;
      double const z =
          (lower[2] + (k + 0.5) * cell_size[2] - center[2]) * inverse_width;
      double const envelope = ::exp(-0.5 * (x * x + y * y + z * z));
      auto macro = initial;
      macro.uy += wake_perturbation_amplitude * envelope * (1.0 - z * z);
      macro.uz += wake_perturbation_amplitude * envelope * y * z;
      return macro;
    });
  };
  if (expected_subdivisions >= 0) {
    preprocess_case.expected_stl_triangle_count =
        std::uint64_t{8} << (2 * expected_subdivisions);
  }
  return preprocess_case;
}

} // namespace sphere3d
