// Benchmark only. Record per-rank peak RSS at MPI shutdown on Linux.
#include <sys/resource.h>
#include <mpi.h>
#include <cstdio>
#include <cstdlib>

extern "C" int MPI_Finalize() {
  int rank = -1, length = 0;
  char host[MPI_MAX_PROCESSOR_NAME] = {};
  struct rusage usage{};
  auto const* visible = std::getenv("CUDA_VISIBLE_DEVICES");
  if (PMPI_Comm_rank(MPI_COMM_WORLD, &rank) == MPI_SUCCESS &&
      PMPI_Get_processor_name(host, &length) == MPI_SUCCESS &&
      getrusage(RUSAGE_SELF, &usage) == 0)
    std::fprintf(stderr, "LBM_TEST_RSS rank=%d host=%.*s kib=%ld gpu=%s\n",
                 rank, length, host, usage.ru_maxrss,
                 visible ? visible : "unset");
  return PMPI_Finalize();
}
