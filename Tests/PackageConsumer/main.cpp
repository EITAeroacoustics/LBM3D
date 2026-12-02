#include <AMReX.H>

#include <Driver.H>
#include <InitialStateWriter.H>

#include <cmath>
#include <utility>

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    lbm3d::CaseDefinition case_definition;
    case_definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
      writer.Fill([] AMREX_GPU_DEVICE(int, int, int) noexcept {
        return lbm3d::Moments{1.0, 0.0, 0.0, 0.0};
      });
    };
    lbm3d::SolverParameters parameters{0.06};
    parameters.max_step = 2;
    lbm3d::Driver driver(parameters, std::move(case_definition));
    driver.Run([](lbm3d::LBM3D const& solver) {
      amrex::Real const mass = solver.TotalMass();
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          std::abs(mass - 4096.0) < 1.e-9,
          "Installed solver must preserve rest-state mass on each AA step.");
    });
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        driver.Solver().Step() == 2,
        "Installed solver must complete both AA parities.");
  }
  amrex::Finalize();
}
