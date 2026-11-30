#include <AMReX.H>
#include <AMReX_ParmParse.H>

#include <Driver.H>

#include <string>
#include <utility>

namespace {

struct RestState {
  amrex::Real rho;
  amrex::Real ux;
  amrex::Real uy;
  amrex::Real uz;
};

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    std::string mode;
    amrex::ParmParse("test").get("mode", mode);
    lbm3d::Problem problem;
    problem.boundary = lbm3d::BoundaryCondition::Periodic;
    problem.initialize = [mode](lbm3d::InitialStateWriter& writer) {
      if (mode == "fill_missing") {
        return;
      }
      auto const rest = [] AMREX_GPU_DEVICE(int, int, int) noexcept {
        return RestState{1.0, 0.0, 0.0, 0.0};
      };
      writer.Fill(rest);
      if (mode == "fill_twice") {
        writer.Fill(rest);
      }
    };

    if (mode == "advance_before_init") {
      lbm3d::LBM3D solver(std::move(problem));
      solver.AdvanceOneStep();
    } else {
      lbm3d::Driver driver(std::move(problem));
      driver.Run();
      if (mode == "run_twice") {
        driver.Run();
      }
    }
  }
  amrex::Finalize();
}
