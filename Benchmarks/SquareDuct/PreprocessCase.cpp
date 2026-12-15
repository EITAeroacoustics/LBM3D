#include "SquareDuctCase.H"
#include <PreprocessCase.H>
#include <InitialMacroWriter.H>

#include <AMReX_ParmParse.H>

#include <cmath>

namespace square_duct {

lbm3d::PreprocessCase MakePreprocessCase() {
  amrex::Real force_y;
  amrex::ParmParse("duct").get("force_y", force_y);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(force_y) && force_y > 0.0,
                                   "duct.force_y must be finite and positive.");
  lbm3d::PreprocessCase preprocess_case;
  for (int d : {0, 2}) {
    preprocess_case.boundary.lo[d] = lbm3d::BoundaryCondition::NoSlipWall;
    preprocess_case.boundary.hi[d] = lbm3d::BoundaryCondition::NoSlipWall;
  }
  preprocess_case.uniform_body_force.y = force_y;
  preprocess_case.initial_condition = [](lbm3d::InitialMacroWriter& writer) {
    writer.Fill([](int, int, int) noexcept {
      return lbm3d::MacroscopicState{1.0, 0.0, 0.0, 0.0};
    });
  };
  return preprocess_case;
}

} // namespace square_duct
