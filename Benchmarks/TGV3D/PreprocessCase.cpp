#include "TGVCase.H"
#include <PreprocessCase.H>
#include <InitialMacroWriter.H>
#include <TaylorGreenVortex.H>

#include <AMReX.H>
#include <AMReX_ParmParse.H>

#include <array>
#include <cmath>

namespace tgv3d {

lbm3d::PreprocessCase MakePreprocessCase() {
  lbm3d::PreprocessCase preprocess_case;
  amrex::ParmParse case_pp("case");
  amrex::Real u0 = 0.02;
  amrex::ParmParse("tgv").query("U0", u0);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(u0), "tgv.U0 must be finite.");
  preprocess_case.initial_condition = [u0](lbm3d::InitialMacroWriter& writer) {
    std::array<amrex::Real, 3> problo{};
    std::array<amrex::Real, 3> probhi{};
    std::array<amrex::Real, 3> dx{};
    for (int axis = 0; axis < 3; ++axis) {
      problo[axis] = writer.Geom().ProbLo(axis);
      probhi[axis] = writer.Geom().ProbHi(axis);
      dx[axis] = writer.Geom().CellSize(axis);
    }
    writer.Fill([=](int i, int j, int k) noexcept {
      return tgv3d::InitializeCell(i, j, k, problo, probhi, dx, u0);
    });
  };

  int body_force = 0;
  case_pp.query("body_force", body_force);
  if (body_force == 1) {
    case_pp.get("force_x", preprocess_case.uniform_body_force.x);
    case_pp.get("force_y", preprocess_case.uniform_body_force.y);
    case_pp.get("force_z", preprocess_case.uniform_body_force.z);
  } else if (body_force != 0) {
    amrex::Abort("case.body_force supports only 0 (none) or 1 (uniform).");
  }
  return preprocess_case;
}

} // namespace tgv3d
