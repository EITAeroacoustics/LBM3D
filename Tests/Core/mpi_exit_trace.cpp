// Linux/Open MPI diagnostic only. Never link this into production.
#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <unistd.h>

namespace {
int world_rank = -1;

void Record(char const* event, int result) {
  timespec now{};
  clock_gettime(CLOCK_REALTIME, &now);
  dprintf(STDERR_FILENO, "LBM_EXIT pid=%ld rank=%d t=%ld.%09ld %s rc=%d\n",
          static_cast<long>(getpid()), world_rank,
          static_cast<long>(now.tv_sec), now.tv_nsec, event, result);
}

void AtExit() { Record("atexit", 0); }

int Initialized(int result) {
  if (result == MPI_SUCCESS) {
    PMPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    std::atexit(AtExit);
  }
  Record("init", result);
  return result;
}
} // namespace

extern "C" int MPI_Init(int* argc, char*** argv) {
  return Initialized(PMPI_Init(argc, argv));
}

extern "C" int MPI_Init_thread(int* argc, char*** argv, int required,
                               int* provided) {
  return Initialized(PMPI_Init_thread(argc, argv, required, provided));
}

extern "C" int MPI_Finalize() {
  Record("enter", 0);
  int const result = PMPI_Finalize();
  Record("return", result);
  return result;
}
