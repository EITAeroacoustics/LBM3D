#include <AMReX.H>
#include <AMReX_BLProfiler.H>
#ifdef LBM_TIMING
#include <AMReX_GpuDevice.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#endif

#include <Driver.H>
#include "TGVProblem.H"

#include <ostream>

using namespace amrex;

int main(int argc, char *argv[]) {
  amrex::Initialize(argc, argv);

  {
    BL_PROFILE("main()");
    lbm3d::Driver driver(tgv3d::MakeInitializer());
#ifdef LBM_TIMING
    double measured_start = 0.0;
    driver.Run([&](lbm3d::LBM3D const& solver) {
      if (solver.Step() == 100) {
        Gpu::streamSynchronizeAll();
        ParallelDescriptor::Barrier();
        Print() << "LBM_TIMING_START step=100" << std::endl;
        ParallelDescriptor::Barrier();
        measured_start = amrex::second();
      } else if (solver.Step() == 600) {
        Gpu::streamSynchronizeAll();
        double elapsed = amrex::second() - measured_start;
        ParallelDescriptor::ReduceRealMax(elapsed);
        Print() << "LBM_BASELINE_TIMING steps=500 elapsed_max_s="
                << elapsed << " sec_per_step=" << elapsed / 500.0 << '\n';
      }
    });
#else
    driver.Run();
#endif
  }

  amrex::Finalize();
}
