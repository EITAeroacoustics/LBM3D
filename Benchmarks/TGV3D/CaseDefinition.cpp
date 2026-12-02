#include "TGVCase.H"
#include <InitialStateWriter.H>
#include <TaylorGreenVortex.H>

#include <AMReX_ParmParse.H>

#include <cmath>

namespace tgv3d {

lbm3d::CaseDefinition MakeCaseDefinition() {
  amrex::Real u0 = 0.02;
  amrex::ParmParse("tgv").query("U0", u0);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(u0), "tgv.U0 must be finite.");
  lbm3d::CaseDefinition case_definition;
  case_definition.initial_condition = [u0](lbm3d::InitialStateWriter& writer) {
    auto const problo = writer.Geom().ProbLoArray();
    auto const probhi = writer.Geom().ProbHiArray();
    auto const dx = writer.Geom().CellSizeArray();
    writer.Fill([=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      return tgv3d::InitializeCell(i, j, k, problo, probhi, dx, u0);
    });
  };
  return case_definition;
}

} // namespace tgv3d
