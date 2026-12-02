#include "SquareDuctProblem.H"

#include <AMReX_ParmParse.H>

#include <cmath>

namespace square_duct {

namespace {

struct RestState {
  amrex::Real rho;
  amrex::Real ux;
  amrex::Real uy;
  amrex::Real uz;
};

} // namespace

lbm3d::Problem MakeProblem() {
  amrex::Real force_y;
  amrex::ParmParse("duct").get("force_y", force_y);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(force_y) && force_y > 0.0,
                                   "duct.force_y must be finite and positive.");
  lbm3d::Problem problem;
  for (int d : {0, 2}) {
    problem.boundary.lo[d] = lbm3d::BoundaryCondition::NoSlipWall;
    problem.boundary.hi[d] = lbm3d::BoundaryCondition::NoSlipWall;
  }
  problem.body_force.y = force_y;
  problem.initialize = [](lbm3d::InitialStateWriter& writer) {
    writer.Fill([] AMREX_GPU_DEVICE(int, int, int) noexcept {
      return RestState{1.0, 0.0, 0.0, 0.0};
    });
  };
  return problem;
}

} // namespace square_duct
