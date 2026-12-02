#include <AMReX.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <Driver.H>
#include <SolverInput.H>

#include "TGVCase.H"
#include "FieldSummary.H"
#include "TgvDiagnostics.H"

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    int online_interval = 0;
    amrex::ParmParse("lbm3d").query("tgv_metrics_interval", online_interval);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        online_interval >= 0,
        "lbm3d.tgv_metrics_interval must be nonnegative.");
    lbm3d::Driver driver(lbm3d::ReadSolverParameters(),
                         tgv3d::MakeCaseDefinition());
    lbm3d::LBM3D const& solver = driver.Solver();
    int last_online_step = -1;
    if (online_interval > 0) {
      driver.Run([&](lbm3d::LBM3D const& current) {
        int const step = current.Step();
        if (step == 1 || step % online_interval == 0) {
          tgv3d::PrintOnlineTgvMetrics(current);
          last_online_step = step;
        }
      });
      if (solver.Step() != last_online_step) {
        tgv3d::PrintOnlineTgvMetrics(solver);
      }
    } else {
      driver.Run();
    }

    tgv3d::PrintSummaries(solver);
    if (online_interval > 0) {
      amrex::Print() << "TGV_PRECISION real_bytes=" << sizeof(amrex::Real)
                     << '\n';
    } else {
      tgv3d::PrintTgvMetrics(solver);
    }
  }
  amrex::Finalize();
}
