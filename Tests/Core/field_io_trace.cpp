// Test-only link wrappers for a separate diagnostic replay with static HDF5.
// Never link into the production or timed executables.
#include <mpi.h>
#include <hdf5.h>
#include <cstdio>
#include <cstdint>

namespace {
struct Transfers {
  int calls = 0, empty = 0;
  std::int64_t bytes = 0;
  double seconds = 0;
  double open = 0, flush = 0;
} transfers;
int exchanges = 0;
} // namespace

extern "C" int __wrap_MPI_Alltoall(void const* send, int sc, MPI_Datatype st,
                                   void* recv, int rc, MPI_Datatype rt,
                                   MPI_Comm comm) {
  ++exchanges;
  return PMPI_Alltoall(send, sc, st, recv, rc, rt, comm);
}

extern "C" hid_t __real_H5Fopen(char const*, unsigned, hid_t);
extern "C" hid_t __wrap_H5Fopen(char const* path, unsigned flags,
                                hid_t access) {
  auto start = PMPI_Wtime();
  auto file = __real_H5Fopen(path, flags, access);
  transfers.open += PMPI_Wtime() - start;
  return file;
}
extern "C" hid_t __real_H5Fcreate(char const*, unsigned, hid_t, hid_t);
extern "C" hid_t __wrap_H5Fcreate(char const* path, unsigned flags,
                                  hid_t create, hid_t access) {
  auto start = PMPI_Wtime();
  auto file = __real_H5Fcreate(path, flags, create, access);
  transfers.open += PMPI_Wtime() - start;
  return file;
}
extern "C" herr_t __real_H5Fflush(hid_t, H5F_scope_t);
extern "C" herr_t __wrap_H5Fflush(hid_t file, H5F_scope_t scope) {
  auto start = PMPI_Wtime();
  auto status = __real_H5Fflush(file, scope);
  transfers.flush += PMPI_Wtime() - start;
  return status;
}

extern "C" herr_t __real_H5Dwrite(hid_t, hid_t, hid_t, hid_t, hid_t,
                                  void const*);
extern "C" herr_t __wrap_H5Dwrite(hid_t set, hid_t type, hid_t mem, hid_t space,
                                  hid_t dxpl, void const* values) {
  auto start = PMPI_Wtime();
  auto status = __real_H5Dwrite(set, type, mem, space, dxpl, values);
  transfers.seconds += PMPI_Wtime() - start;
  if (status >= 0 && dxpl != H5P_DEFAULT && mem != H5S_ALL) {
    ++transfers.calls;
    auto rows = H5Sget_select_npoints(mem);
    transfers.empty += rows == 0;
    transfers.bytes += rows * H5Tget_size(type);
  }
  return status;
}
extern "C" herr_t __real_H5Fclose(hid_t);
extern "C" herr_t __wrap_H5Fclose(hid_t file) {
  char path[1024]{};
  H5Fget_name(file, path, sizeof(path));
  auto start = PMPI_Wtime();
  auto status = __real_H5Fclose(file);
  auto close = PMPI_Wtime() - start;
  if (transfers.calls) {
    int rank = 0;
    PMPI_Comm_rank(MPI_COMM_WORLD, &rank);
    std::fprintf(stderr,
                 "FIELD_TRACE rank=%d file=%s writes=%d empty=%d "
                 "bytes=%lld write_s=%.9g close_s=%.9g alltoall=%d "
                 "open_s=%.9g flush_s=%.9g\n",
                 rank, path, transfers.calls, transfers.empty,
                 static_cast<long long>(transfers.bytes), transfers.seconds,
                 close, exchanges, transfers.open, transfers.flush);
  }
  transfers = {};
  exchanges = 0;
  return status;
}
