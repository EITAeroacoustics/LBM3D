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
  result.initial_condition = [uniform](InitialMacroWriter& writer) {
    writer.Fill([uniform](int, int, int) noexcept { return uniform; });
  };
  if (case_pp.contains("x_min.type")) {
    auto& boundary = result.boundary;
    boundary.per_face = true;
    for (int face = 0; face < 6; ++face) {
      int const axis = face / 2;
      std::string const key =
          std::string(1, "xyz"[axis]) + (face % 2 ? "_max." : "_min.");
      std::string type;
      case_pp.get(key + "type", type);
      auto& condition = face % 2 ? boundary.hi[axis] : boundary.lo[axis];
      if (type == "periodic")
        condition = BoundaryCondition::Periodic;
      else if (type == "symmetry")
        condition = BoundaryCondition::Symmetry;
      else if (type == "slip_wall")
        condition = BoundaryCondition::SlipWall;
      else if (type == "no_slip_wall")
        condition = BoundaryCondition::NoSlipWall;
      else if (type == "velocity_inlet")
        condition = BoundaryCondition::VelocityInlet;
      else if (type == "density_outlet")
        condition = BoundaryCondition::DensityOutlet;
      else if (type == "far_field")
        condition = BoundaryCondition::FarField;
      else
        amrex::Abort("Unknown boundary type: " + type);
      auto& state = boundary.states[face];
      if (condition == BoundaryCondition::DensityOutlet ||
          condition == BoundaryCondition::FarField)
        case_pp.get(key + "density", state.density);
      if (condition == BoundaryCondition::VelocityInlet ||
          condition == BoundaryCondition::FarField) {
        amrex::Vector<amrex::Real> velocity;
        case_pp.getarr(key + "velocity", velocity, 0, 3);
        for (int d = 0; d < 3; ++d)
          state.velocity[d] = velocity[d];
      }
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(BoundaryConfigurationValid(boundary) &&
                                         OpenBoundaryValuesValid(boundary),
                                     "Invalid face boundary configuration.");
  } else {
    for (int d = 0; d < 3; ++d) {
      std::string boundary = "periodic";
      case_pp.query(std::string("boundary_") + "xyz"[d], boundary);
      if (boundary == "no_slip_wall") {
        result.boundary.lo[d] = BoundaryCondition::NoSlipWall;
        result.boundary.hi[d] = BoundaryCondition::NoSlipWall;
      } else if (boundary == "symmetry") {
        result.boundary.lo[d] = BoundaryCondition::Symmetry;
        result.boundary.hi[d] = BoundaryCondition::Symmetry;
      } else if (boundary == "inlet_outlet" && d == 0) {
        result.boundary.lo[d] = BoundaryCondition::VelocityInlet;
        result.boundary.hi[d] = BoundaryCondition::DensityOutlet;
      } else if (boundary == "far_field" && d > 0) {
        result.boundary.lo[d] = BoundaryCondition::FarField;
        result.boundary.hi[d] = BoundaryCondition::FarField;
      } else {
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            boundary == "periodic", "Uniform case boundary must be periodic, "
                                    "no_slip_wall, symmetry, x inlet_outlet, "
                                    "or y/z far_field.");
      }
    }
    if (HasOpenBoundary(result.boundary)) {
      result.boundary.reference_velocity = {uniform.ux, uniform.uy, uniform.uz};
    }
    case_pp.query("outlet_rho", result.boundary.reference_density);
  }
  case_pp.query("force_x", result.uniform_body_force.x);
  case_pp.query("force_y", result.uniform_body_force.y);
  case_pp.query("force_z", result.uniform_body_force.z);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      BodyForceFinite(result.uniform_body_force),
      "Uniform body force components must be finite.");
  return result;
}

} // namespace lbm3d
