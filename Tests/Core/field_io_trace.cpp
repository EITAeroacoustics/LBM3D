// Test-only link wrappers for a separate diagnostic replay with static HDF5.
// Never link into the production or timed executables.
#include <mpi.h>
#include <hdf5.h>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <limits>

namespace {
struct Transfers {
  int calls = 0, empty = 0;
  unsigned long long bytes = 0, selection_bytes = 0, segments = 0;
  unsigned long long min_segment_bytes = 0, max_segment_bytes = 0;
  double seconds = 0;
  double open = 0, flush = 0;
} transfers;
int exchanges = 0;

void Check(bool valid) {
  if (!valid) {
    std::fprintf(stderr, "FIELD_TRACE cannot account for HDF5 selection\n");
    PMPI_Abort(MPI_COMM_WORLD, 1);
    std::abort();
  }
}

void Segment(unsigned long long bytes) {
  Check(bytes != 0 && bytes <= std::numeric_limits<unsigned long long>::max() -
                                   transfers.selection_bytes);
  transfers.selection_bytes += bytes;
  if (!transfers.segments || bytes < transfers.min_segment_bytes)
    transfers.min_segment_bytes = bytes;
  transfers.max_segment_bytes = std::max(transfers.max_segment_bytes, bytes);
  ++transfers.segments;
}

// Count contiguous logical dataset spans within one successful H5Dwrite.
// No physical file offsets, subfile stripe sizes or disk requests are inferred.
void TraceSelection(hid_t set, hid_t type, hid_t memory, hid_t file) {
  hid_t const space = file == H5S_ALL ? H5Dget_space(set) : file;
  Check(space >= 0);
  auto const points = H5Sget_select_npoints(space);
  Check(points >= 0 &&
        (memory == H5S_ALL || H5Sget_select_npoints(memory) == points));
  ++transfers.calls;
  transfers.empty += points == 0;
  if (points) {
    auto const stored = H5Dget_type(set);
    Check(stored >= 0);
    auto const width = H5Tget_size(stored);
    auto const source = H5Tget_size(type);
    Check(H5Tclose(stored) >= 0 && width && source);
    constexpr auto limit = std::numeric_limits<unsigned long long>::max();
    auto const count = static_cast<unsigned long long>(points);
    Check(count <= (limit - transfers.bytes) / source &&
          count <= limit / width);
    transfers.bytes += count * source;

    // Use element offsets, then scale once by the stored datatype size.
    // Carry the last run across pages, even for a large contiguous selection.
    constexpr std::size_t capacity = 128;
    hsize_t offsets[capacity];
    std::size_t lengths[capacity];
    auto const iter = H5Ssel_iter_create(space, 1, 0);
    Check(iter >= 0);
    hsize_t end = 0;
    auto const before = transfers.selection_bytes;
    unsigned long long remaining = count, run = 0;
    while (remaining) {
      std::size_t sequences = 0, elements = 0;
      auto const request = std::min(remaining, 1ULL << 20);
      Check(H5Ssel_iter_get_seq_list(iter, capacity, request, &sequences,
                                     &elements, offsets, lengths) >= 0 &&
            sequences > 0 && sequences <= capacity && elements > 0 &&
            elements <= request);
      remaining -= elements;
      for (std::size_t i = 0; i < sequences; ++i) {
        Check(lengths[i] && lengths[i] <= elements);
        elements -= lengths[i];
        if (run && offsets[i] != end) {
          Segment(run * width);
          run = 0;
        }
        run += lengths[i];
        end = offsets[i] + lengths[i];
      }
      Check(elements == 0);
    }
    Segment(run * width);
    Check(H5Ssel_iter_close(iter) >= 0 &&
          transfers.selection_bytes - before == count * width);
  }
  if (file == H5S_ALL)
    Check(H5Sclose(space) >= 0);
}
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
  if (status >= 0 && dxpl != H5P_DEFAULT)
    TraceSelection(set, type, mem, space);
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
                 "bytes=%llu write_s=%.9g close_s=%.9g alltoall=%d "
                 "open_s=%.9g flush_s=%.9g segments=%llu selection_bytes=%llu "
                 "min_segment_bytes=%llu max_segment_bytes=%llu\n",
                 rank, path, transfers.calls, transfers.empty, transfers.bytes,
                 transfers.seconds, close, exchanges, transfers.open,
                 transfers.flush, transfers.segments, transfers.selection_bytes,
                 transfers.min_segment_bytes, transfers.max_segment_bytes);
  }
  transfers = {};
  exchanges = 0;
  return status;
}
