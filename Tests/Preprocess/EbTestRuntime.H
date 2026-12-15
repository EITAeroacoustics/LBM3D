#ifndef LBM3D_TESTS_PREPROCESS_EB_TEST_RUNTIME_H_
#define LBM3D_TESTS_PREPROCESS_EB_TEST_RUNTIME_H_

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <mpi.h>

#include <cstdio>
#include <exception>

namespace lbm3d::tests {

// AMReX enters OpenMP regions during startup. Like the CPU preprocessor,
// request threaded MPI before AMReX starts and call MPI on the main thread.
template <class Test> int RunEbTest(int argc, char** argv, Test test) {
  int provided = MPI_THREAD_SINGLE;
  int const init_status =
      MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
  if (init_status != MPI_SUCCESS) {
    std::fprintf(stderr, "MPI_Init_thread failed with code %d.\n", init_status);
    return 1;
  }
  if (provided < MPI_THREAD_FUNNELED) {
    std::fprintf(stderr, "EB tests require MPI_THREAD_FUNNELED, got %d.\n",
                 provided);
    int const abort_status = MPI_Abort(MPI_COMM_WORLD, 1);
    std::fprintf(stderr, "MPI_Abort returned code %d.\n", abort_status);
    return 1;
  }
  amrex::Initialize(argc, argv);
  bool const report = amrex::ParallelDescriptor::IOProcessor();
  try {
    test();
  } catch (std::exception const& error) {
    amrex::Abort(error.what());
  }
  // AMReX did not initialize MPI, so the caller owns finalization.
  amrex::Finalize();
  int const finalize_status = MPI_Finalize();
  if (finalize_status != MPI_SUCCESS) {
    std::fprintf(stderr, "MPI_Finalize failed with code %d.\n",
                 finalize_status);
    return 1;
  }
  if (report)
    std::puts("EB_TEST_MPI_FINALIZED");
  return 0;
}

} // namespace lbm3d::tests
#endif
