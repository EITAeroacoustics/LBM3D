#include "UniformCase.H"
#include "InitialMacroWriter.H"

#include <AMReX_ParmParse.H>

#include <cmath>
#include <string>

namespace lbm3d {

PreprocessCase MakeUniformCase() {
  amrex::ParmParse case_pp("case");
  MacroscopicState uniform{1.0, 0.0, 0.0, 0.0};
  case_pp.query("rho", uniform.rho);
  case_pp.query("ux", uniform.ux);
  case_pp.query("uy", uniform.uy);
  case_pp.query("uz", uniform.uz);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(uniform.rho) && uniform.rho > 0.0 &&
          std::isfinite(uniform.ux) && std::isfinite(uniform.uy) &&
          std::isfinite(uniform.uz),
      "Uniform initial density must be positive and all fields finite.");

  PreprocessCase result;
  int shared_sponge_width = 0;
  case_pp.query("sponge_width_cells", shared_sponge_width);
  result.boundary.inlet_sponge_width_cells = shared_sponge_width;
  result.boundary.outlet_sponge_width_cells = shared_sponge_width;
  result.initial_condition = [uniform](InitialMacroWriter& writer) {
    writer.Fill([uniform](int, int, int) noexcept { return uniform; });
  };
  for (int d = 0; d < 3; ++d) {
    std::string boundary = "periodic";
    case_pp.query(std::string("boundary_") + "xyz"[d], boundary);
    if (boundary == "no_slip_wall") {
      result.boundary.lo[d] = BoundaryCondition::NoSlipWall;
      result.boundary.hi[d] = BoundaryCondition::NoSlipWall;
    } else if (boundary == "inlet_outlet" && d == 0) {
      result.boundary.lo[d] = BoundaryCondition::VelocityInlet;
      result.boundary.hi[d] = BoundaryCondition::PressureOutlet;
      result.boundary.inlet_velocity = {uniform.ux, uniform.uy, uniform.uz};
    } else if (boundary == "far_field" && d > 0) {
      result.boundary.lo[d] = BoundaryCondition::FarField;
      result.boundary.hi[d] = BoundaryCondition::FarField;
      result.boundary.inlet_velocity = {uniform.ux, uniform.uy, uniform.uz};
    } else {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          boundary == "periodic", "Uniform case boundary must be periodic, "
                                  "no_slip_wall, x inlet_outlet, or y/z "
                                  "far_field.");
    }
  }
  case_pp.query("outlet_rho", result.boundary.outlet_density);
  case_pp.query("force_x", result.uniform_body_force.x);
  case_pp.query("force_y", result.uniform_body_force.y);
  case_pp.query("force_z", result.uniform_body_force.z);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(result.uniform_body_force.x) &&
          std::isfinite(result.uniform_body_force.y) &&
          std::isfinite(result.uniform_body_force.z),
      "Uniform body force components must be finite.");
  return result;
}

} // namespace lbm3d
