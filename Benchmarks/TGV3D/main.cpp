#include <AMReX.H>
#include <AMReX_BLProfiler.H>
#ifdef LBM_TIMING
#include <AMReX_GpuDevice.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#endif

#include <Driver.H>
#include <SolverInput.H>
#include "TGVCase.H"

#include <ostream>

using namespace amrex;

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);

  {
    BL_PROFILE("main()");
    lbm3d::Driver driver(lbm3d::ReadSolverParameters(),
                         tgv3d::MakeCaseDefinition());
#ifdef LBM_TIMING
    double measured_start = 0.0;
    driver.Run([&](lbm3d::LBM3D const& solver) {
      if (solver.Step() == 10) {
        Gpu::streamSynchronizeAll();
        ParallelDescriptor::Barrier();
        Print() << "LBM_TIMING_START step=10" << std::endl;
        ParallelDescriptor::Barrier();
        measured_start = amrex::second();
      } else if (solver.Step() == 60) {
        Gpu::streamSynchronizeAll();
        double elapsed = amrex::second() - measured_start;
        ParallelDescriptor::ReduceRealMax(elapsed);
        Print() << "LBM_BASELINE_TIMING steps=50 elapsed_max_s=" << elapsed
                << " sec_per_step=" << elapsed / 50.0 << '\n';
      }
    });
#else
    driver.Run();
#endif
  }

  amrex::Finalize();
}
