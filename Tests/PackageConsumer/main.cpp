#include <AMReX.H>

#include <SingleLevelDriver.H>
#include <GridLayout.H>
#include <InitialStateWriter.H>
#include <PhysicalStateDiagnostics.H>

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
    amrex::Box domain(amrex::IntVect(0), amrex::IntVect(15));
    amrex::RealBox bounds(0.0, 0.0, 0.0, 32.0, 32.0, 32.0);
    amrex::Array<int, 3> periodic{1, 1, 1};
    amrex::Geometry geometry(domain, bounds, 0, periodic);
    // One box leaves extra MPI ranks without local cells.
    amrex::BoxArray boxes(domain);
    lbm3d::GridLayout layout{boxes, amrex::DistributionMapping(boxes)};
    lbm3d::SingleLevelDriver driver(parameters, {}, std::move(case_definition),
                                    geometry, std::move(layout));
    driver.Run([](lbm3d::LBM3D const& solver) {
      amrex::Real const mass = solver.TotalMass();
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          std::abs(mass - 32768.0) < 1.e-9,
          "Installed solver must preserve rest-state mass on each AA step.");
    });
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        driver.Solver().Step() == 2,
        "Installed solver must complete both AA parities.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        lbm3d::CheckPhysicalState(driver.Solver()).Valid(),
        "Installed solver physical-state check must accept a rest state.");
    auto const metrics = lbm3d::ReducePhysicalStateMetrics(driver.Solver());
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        metrics.Valid() && metrics.valid_cells == domain.numPts() &&
            std::abs(metrics.mean_rho - 1.0) < 1.e-12 &&
            std::abs(metrics.mean_kinetic) < 1.e-12,
        "Installed solver metrics must describe the physical rest state.");
  }
  amrex::Finalize();
}
