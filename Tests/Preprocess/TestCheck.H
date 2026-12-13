#ifndef LBM3D_TESTS_PREPROCESS_TEST_CHECK_H_
#define LBM3D_TESTS_PREPROCESS_TEST_CHECK_H_

#include <mpi.h>

#include <cstdio>
#include <cstdlib>

namespace lbm3d::tests {

inline void Check(bool condition, char const* expression, char const* file,
                  int line) {
  if (condition) {
    return;
  }
  std::fprintf(stderr, "%s:%d: check failed: %s\n", file, line, expression);
  MPI_Abort(MPI_COMM_WORLD, 1);
  std::abort();
}

} // namespace lbm3d::tests

#define LBM_TEST_CHECK(expression)                                             \
  ::lbm3d::tests::Check(static_cast<bool>(expression), #expression, __FILE__,  \
                        __LINE__)

#endif
