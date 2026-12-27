#ifndef LBM3D_TESTS_PREPROCESS_EB_TEST_RUNTIME_H_
#define LBM3D_TESTS_PREPROCESS_EB_TEST_RUNTIME_H_

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <cstdio>
#include <exception>

namespace lbm3d::tests {

template <class Test> int RunEbTest(int argc, char** argv, Test test) {
  amrex::Initialize(argc, argv);
  bool const report = amrex::ParallelDescriptor::IOProcessor();
  try {
    test();
  } catch (std::exception const& error) {
    amrex::Abort(error.what());
  }
  amrex::Finalize();
  if (report)
    std::puts("EB_TEST_MPI_FINALIZED");
  return 0;
}

} // namespace lbm3d::tests
#endif
