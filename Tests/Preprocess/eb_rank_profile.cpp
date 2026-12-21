// Linux T72 instrumentation. Preload only into MPI ranks, never the launcher.
#include <mpi.h>
#include <sys/resource.h>

#include "../Core/ArchiveDigest.H"
#include <atomic>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>

// T72 also checks every archived byte offline. Keep this independent of
// the production reader and cross-check it with the Python FNV-1a reference.
extern "C" std::uint64_t EbDigest(unsigned char const* data, std::size_t size) {
  return lbm3d::test::ArchiveDigest(data, size);
}

namespace {
// Subfiling pairs nonblocking requests with blocking calls on IOC threads.
std::atomic<long long> blocking_sent{0}, blocking_received{0};
std::atomic<long long> sent{0}, received{0};
std::atomic<long long> wait_ns{0}, stl_ns{0};
std::atomic<bool> invalid{false};
double start = 0.;

void Record(std::atomic<long long>& counter, int result, int peer, int count,
            MPI_Datatype type) {
  if (result != MPI_SUCCESS) {
    invalid.store(true, std::memory_order_relaxed);
    return;
  }
  if (peer == MPI_PROC_NULL || count == 0)
    return;
  MPI_Count width = 0;
  if (PMPI_Type_size_x(type, &width) != MPI_SUCCESS || width < 0 ||
      width > std::numeric_limits<long long>::max() / count) {
    invalid.store(true, std::memory_order_relaxed);
    return;
  }
  counter.fetch_add(count * width, std::memory_order_relaxed);
}
} // namespace

extern "C" int MPI_Init_thread(int* argc, char*** argv, int required,
                               int* provided) {
  int const result = PMPI_Init_thread(argc, argv, required, provided);
  start = PMPI_Wtime();
  return result;
}

extern "C" int MPI_Init(int* argc, char*** argv) {
  int const result = PMPI_Init(argc, argv);
  start = PMPI_Wtime();
  return result;
}

extern "C" int MPI_File_read_at_all(MPI_File file, MPI_Offset offset,
                                    void* data, int count, MPI_Datatype type,
                                    MPI_Status* status) {
  double const before = PMPI_Wtime();
  int const result =
      PMPI_File_read_at_all(file, offset, data, count, type, status);
  stl_ns.fetch_add(static_cast<long long>((PMPI_Wtime() - before) * 1e9),
                   std::memory_order_relaxed);
  return result;
}

extern "C" int MPI_Send(void const* data, int count, MPI_Datatype type,
                        int destination, int tag, MPI_Comm comm) {
  int const result = PMPI_Send(data, count, type, destination, tag, comm);
  Record(blocking_sent, result, destination, count, type);
  return result;
}

extern "C" int MPI_Recv(void* data, int count, MPI_Datatype type, int source,
                        int tag, MPI_Comm comm, MPI_Status* status) {
  MPI_Status actual{};
  if (status == MPI_STATUS_IGNORE)
    status = &actual;
  int const result = PMPI_Recv(data, count, type, source, tag, comm, status);
  if (result != MPI_SUCCESS) {
    invalid.store(true, std::memory_order_relaxed);
  } else if (source != MPI_PROC_NULL) {
    MPI_Count bytes = 0;
    if (PMPI_Get_elements_x(status, MPI_BYTE, &bytes) != MPI_SUCCESS ||
        bytes < 0)
      invalid.store(true, std::memory_order_relaxed);
    else
      blocking_received.fetch_add(bytes, std::memory_order_relaxed);
  }
  return result;
}

extern "C" int MPI_Isend(void const* data, int count, MPI_Datatype type,
                         int destination, int tag, MPI_Comm comm,
                         MPI_Request* request) {
  int const result =
      PMPI_Isend(data, count, type, destination, tag, comm, request);
  Record(sent, result, destination, count, type);
  return result;
}

extern "C" int MPI_Irecv(void* data, int count, MPI_Datatype type, int source,
                         int tag, MPI_Comm comm, MPI_Request* request) {
  // T72 requires exact-size nonblocking receives. Count posted capacity,
  // not completion bytes. A short message must fail the balance check.
  int const result = PMPI_Irecv(data, count, type, source, tag, comm, request);
  Record(received, result, source, count, type);
  return result;
}

extern "C" int MPI_Wait(MPI_Request* request, MPI_Status* status) {
  double const before = PMPI_Wtime();
  int const result = PMPI_Wait(request, status);
  wait_ns.fetch_add(static_cast<long long>((PMPI_Wtime() - before) * 1e9),
                    std::memory_order_relaxed);
  if (result != MPI_SUCCESS)
    invalid.store(true, std::memory_order_relaxed);
  return result;
}

extern "C" int MPI_Finalize() {
  int rank = -1;
  PMPI_Comm_rank(MPI_COMM_WORLD, &rank);
  rusage resources{};
  getrusage(RUSAGE_SELF, &resources);
  std::ifstream io("/proc/self/io");
  std::string field;
  long long value = 0, read_bytes = -1, written_bytes = -1;
  while (io >> field >> value) {
    if (field == "rchar:")
      read_bytes = value;
    if (field == "wchar:")
      written_bytes = value;
  }
  std::fprintf(stderr,
               "EB_PROFILE rank=%d elapsed_s=%.6f rss_kib=%ld isend=%lld "
               "irecv=%lld send=%lld recv=%lld mpi_invalid=%d wait_s=%.6f "
               "file_read_collective_s=%.6f "
               "rchar=%lld wchar=%lld\n",
               rank, PMPI_Wtime() - start, resources.ru_maxrss, sent.load(),
               received.load(), blocking_sent.load(), blocking_received.load(),
               invalid.load(), wait_ns.load() * 1e-9, stl_ns.load() * 1e-9,
               read_bytes, written_bytes);
  return PMPI_Finalize();
}
