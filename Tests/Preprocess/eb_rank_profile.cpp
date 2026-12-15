// Linux T72 instrumentation. Preload only into MPI ranks, never the launcher.
#include <mpi.h>
#include <sys/resource.h>

#include "../Core/ArchiveDigest.H"
#include <cstdio>
#include <fstream>
#include <string>

// T72 also checks every archived byte offline. Keep this independent of
// the production reader and cross-check it with the Python FNV-1a reference.
extern "C" std::uint64_t EbDigest(unsigned char const* data, std::size_t size) {
  return lbm3d::test::ArchiveDigest(data, size);
}

namespace {
long long sent = 0;
long long received = 0;
double wait_seconds = 0.;
double stl_seconds = 0.;
double start = 0.;

long long Bytes(int count, MPI_Datatype type) {
  int width = 0;
  PMPI_Type_size(type, &width);
  return static_cast<long long>(count) * width;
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
  stl_seconds += PMPI_Wtime() - before;
  return result;
}

extern "C" int MPI_Isend(void const* data, int count, MPI_Datatype type,
                         int destination, int tag, MPI_Comm comm,
                         MPI_Request* request) {
  sent += Bytes(count, type);
  return PMPI_Isend(data, count, type, destination, tag, comm, request);
}

extern "C" int MPI_Irecv(void* data, int count, MPI_Datatype type, int source,
                         int tag, MPI_Comm comm, MPI_Request* request) {
  received += Bytes(count, type);
  return PMPI_Irecv(data, count, type, source, tag, comm, request);
}

extern "C" int MPI_Wait(MPI_Request* request, MPI_Status* status) {
  double const before = PMPI_Wtime();
  int const result = PMPI_Wait(request, status);
  wait_seconds += PMPI_Wtime() - before;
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
               "irecv=%lld wait_s=%.6f file_read_collective_s=%.6f "
               "rchar=%lld wchar=%lld\n",
               rank, PMPI_Wtime() - start, resources.ru_maxrss, sent, received,
               wait_seconds, stl_seconds, read_bytes, written_bytes);
  return PMPI_Finalize();
}
