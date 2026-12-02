#include "TGVCase.H"
#include <InitialStateWriter.H>
#include <Moments.H>
#include <TaylorGreenVortex.H>

#include <AMReX.H>
#include <AMReX_ParmParse.H>

#include <cmath>

namespace tgv3d {

lbm3d::CaseDefinition MakeCaseDefinition() {
  lbm3d::CaseDefinition case_definition;
  amrex::ParmParse case_pp("case");
  int initial_field = 1;
  case_pp.query("initial_field", initial_field);
  if (initial_field == 0) {
    lbm3d::Moments uniform{1.0, 0.0, 0.0, 0.0};
    case_pp.query("rho", uniform.rho);
    case_pp.query("ux", uniform.ux);
    case_pp.query("uy", uniform.uy);
    case_pp.query("uz", uniform.uz);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::isfinite(uniform.rho) && uniform.rho > 0.0 &&
            std::isfinite(uniform.ux) && std::isfinite(uniform.uy) &&
            std::isfinite(uniform.uz),
        "Uniform initial density must be positive and all fields finite.");
    case_definition.initial_condition =
        [uniform](lbm3d::InitialStateWriter& writer) {
          writer.Fill([uniform] AMREX_GPU_DEVICE(int, int, int) noexcept {
            return uniform;
          });
        };
  } else if (initial_field == 1) {
    amrex::Real u0 = 0.02;
    amrex::ParmParse("tgv").query("U0", u0);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(u0),
                                     "tgv.U0 must be finite.");
    case_definition.initial_condition =
        [u0](lbm3d::InitialStateWriter& writer) {
          auto const problo = writer.Geom().ProbLoArray();
          auto const probhi = writer.Geom().ProbHiArray();
          auto const dx = writer.Geom().CellSizeArray();
          writer.Fill([=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
            return tgv3d::InitializeCell(i, j, k, problo, probhi, dx, u0);
          });
        };
  } else {
    amrex::Abort("case.initial_field supports only 0 (uniform) or 1 (TGV).");
  }

  int body_force = 0;
  case_pp.query("body_force", body_force);
  if (body_force == 1) {
    case_pp.get("force_x", case_definition.uniform_body_force.x);
    case_pp.get("force_y", case_definition.uniform_body_force.y);
    case_pp.get("force_z", case_definition.uniform_body_force.z);
  } else if (body_force != 0) {
    amrex::Abort("case.body_force supports only 0 (none) or 1 (uniform).");
  }
  return case_definition;
}

} // namespace tgv3d
