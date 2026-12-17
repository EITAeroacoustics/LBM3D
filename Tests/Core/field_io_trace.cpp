// Test-only link wrappers for a separate diagnostic replay with static HDF5.
// Never link into the production or timed executables.
#include <mpi.h>
#include <hdf5.h>
#include <cstdio>
#include <cstdint>

namespace {
struct Transfers {
  int calls = 0, collective = 0, empty = 0;
  std::int64_t bytes = 0;
  double seconds = 0;
  std::uint32_t cause = 0;
} transfers;
int exchanges = 0;
} // namespace

extern "C" int __wrap_MPI_Alltoall(void const* send, int sc, MPI_Datatype st,
                                   void* recv, int rc, MPI_Datatype rt,
                                   MPI_Comm comm) {
  ++exchanges;
  return PMPI_Alltoall(send, sc, st, recv, rc, rt, comm);
}

extern "C" herr_t __real_H5Dwrite(hid_t, hid_t, hid_t, hid_t, hid_t,
                                  void const*);
extern "C" herr_t __wrap_H5Dwrite(hid_t set, hid_t type, hid_t mem, hid_t space,
                                  hid_t dxpl, void const* values) {
  auto start = PMPI_Wtime();
  auto status = __real_H5Dwrite(set, type, mem, space, dxpl, values);
  transfers.seconds += PMPI_Wtime() - start;
  if (status >= 0 && dxpl != H5P_DEFAULT && mem != H5S_ALL) {
    H5D_mpio_actual_io_mode_t mode{};
    std::uint32_t local = 0, global = 0;
    if (H5Pget_mpio_actual_io_mode(dxpl, &mode) < 0 ||
        H5Pget_mpio_no_collective_cause(dxpl, &local, &global) < 0)
      PMPI_Abort(MPI_COMM_WORLD, 2);
    ++transfers.calls;
    transfers.collective += mode == H5D_MPIO_CONTIGUOUS_COLLECTIVE ||
                            mode == H5D_MPIO_CHUNK_COLLECTIVE;
    transfers.cause |= global;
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
                 "FIELD_TRACE rank=%d file=%s writes=%d collective=%d empty=%d "
                 "cause=%u bytes=%lld write_s=%.9g close_s=%.9g alltoall=%d\n",
                 rank, path, transfers.calls, transfers.collective,
                 transfers.empty, transfers.cause,
                 static_cast<long long>(transfers.bytes), transfers.seconds,
                 close, exchanges);
    transfers = {};
  }
  exchanges = 0;
  return status;
}
