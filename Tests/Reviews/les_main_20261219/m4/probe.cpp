// Relink only the diagnostic executable. No changes to solver objects.
#include <mpi.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#ifdef M4_TRACE
#include <dlfcn.h>
#include <map>
#endif

namespace lbm3d {
class LBM3D;
namespace detail {
class RunControl;
}
} // namespace lbm3d
using Control = lbm3d::detail::RunControl;
using Level = lbm3d::LBM3D;
#define END_STEP _ZNK5lbm3d6detail10RunControl10FinishStepERKNS_5LBM3DE
#define JOIN(a, b) a##b
#define LABEL(a, b) JOIN(a, b)
extern "C" bool LABEL(__real_, END_STEP)(Control const*, Level const&);

namespace {
void Check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "M4 CUDA: %s\n", cudaGetErrorString(status));
    std::abort();
  }
}

#ifdef M4_TRACE
struct Counters {
  long long send = 0, receive = 0, send_calls = 0, recv_calls = 0,
            collective = 0, collective_recv = 0, alltoall = 0, reductions = 0,
            reduce_bytes = 0, bcast = 0;
};
struct Kernel {
  unsigned long long calls = 0, threads = 0;
};
std::map<void const*, Kernel> kernels;
Counters totals;
bool active = false;
int rank;
size_t peak = 0;
void Memory() {
  size_t avail, capacity;
  Check(cudaMemGetInfo(&avail, &capacity));
  peak = std::max(peak, capacity - avail);
}
long long Bytes(int count, MPI_Datatype type) {
  int size;
  PMPI_Type_size(type, &size);
  return static_cast<long long>(count) * size;
}
void Peer(long long& sum, long long& calls, int n, MPI_Datatype type, int peer,
          MPI_Comm comm) {
  int self;
  PMPI_Comm_rank(comm, &self);
  if (peer != self && peer != MPI_PROC_NULL) {
    sum += Bytes(n, type);
    ++calls;
  }
}
void Collective(int const* sc, int const* rc, MPI_Datatype st, MPI_Datatype rt,
                MPI_Comm comm, bool uniform) {
  int self, size;
  PMPI_Comm_rank(comm, &self);
  PMPI_Comm_size(comm, &size);
  ++totals.alltoall;
  for (int i = 0; i < size; i++)
    if (i != self) {
      totals.collective += Bytes(sc[uniform ? 0 : i], st);
      totals.collective_recv += Bytes(rc[uniform ? 0 : i], rt);
    }
}
#endif
} // namespace

#ifdef M4_TRACE
extern "C" int MPI_Isend(void const* buf, int n, MPI_Datatype t, int dst,
                         int tag, MPI_Comm comm, MPI_Request* req) {
  if (active)
    Peer(totals.send, totals.send_calls, n, t, dst, comm);
  return PMPI_Isend(buf, n, t, dst, tag, comm, req);
}
extern "C" int MPI_Irecv(void* buf, int n, MPI_Datatype t, int src, int tag,
                         MPI_Comm comm, MPI_Request* req) {
  if (active)
    Peer(totals.receive, totals.recv_calls, n, t, src, comm);
  return PMPI_Irecv(buf, n, t, src, tag, comm, req);
}
extern "C" int MPI_Send(void const* buf, int n, MPI_Datatype t, int dst,
                        int tag, MPI_Comm comm) {
  if (active)
    Peer(totals.send, totals.send_calls, n, t, dst, comm);
  return PMPI_Send(buf, n, t, dst, tag, comm);
}
extern "C" int MPI_Recv(void* buf, int n, MPI_Datatype t, int src, int tag,
                        MPI_Comm comm, MPI_Status* status) {
  if (active)
    Peer(totals.receive, totals.recv_calls, n, t, src, comm);
  return PMPI_Recv(buf, n, t, src, tag, comm, status);
}
extern "C" int MPI_Alltoallv(void const* a, int const* sc, int const* sd,
                             MPI_Datatype st, void* b, int const* rc,
                             int const* rd, MPI_Datatype rt, MPI_Comm comm) {
  if (active)
    Collective(a == MPI_IN_PLACE ? rc : sc, rc, a == MPI_IN_PLACE ? rt : st, rt,
               comm, false);
  return PMPI_Alltoallv(a, sc, sd, st, b, rc, rd, rt, comm);
}
extern "C" int MPI_Alltoall(void const* a, int sc, MPI_Datatype st, void* b,
                            int rc, MPI_Datatype rt, MPI_Comm comm) {
  if (active)
    Collective(a == MPI_IN_PLACE ? &rc : &sc, &rc, a == MPI_IN_PLACE ? rt : st,
               rt, comm, true);
  return PMPI_Alltoall(a, sc, st, b, rc, rt, comm);
}
extern "C" int MPI_Allreduce(void const* a, void* b, int n, MPI_Datatype t,
                             MPI_Op op, MPI_Comm comm) {
  if (active) {
    ++totals.reductions;
    totals.reduce_bytes += Bytes(n, t);
  }
  return PMPI_Allreduce(a, b, n, t, op, comm);
}
extern "C" int MPI_Reduce(void const* a, void* b, int n, MPI_Datatype t,
                          MPI_Op op, int root, MPI_Comm comm) {
  if (active) {
    ++totals.reductions;
    totals.reduce_bytes += Bytes(n, t);
  }
  return PMPI_Reduce(a, b, n, t, op, root, comm);
}
extern "C" int MPI_Bcast(void* buf, int n, MPI_Datatype type, int root,
                         MPI_Comm comm) {
  if (active)
    ++totals.bcast;
  return PMPI_Bcast(buf, n, type, root, comm);
}
extern "C" cudaError_t __real_cudaLaunchKernel(void const*, dim3, dim3, void**,
                                               size_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaLaunchKernel(void const* f, dim3 grid,
                                               dim3 block, void** args,
                                               size_t shared, cudaStream_t s) {
  if (active) {
    auto& k = kernels[f];
    ++k.calls;
    k.threads += 1ULL * grid.x * grid.y * grid.z * block.x * block.y * block.z;
  }
  return __real_cudaLaunchKernel(f, grid, block, args, shared, s);
}
#endif

extern "C" bool LABEL(__wrap_, END_STEP)(Control const* self,
                                         Level const& level) {
  bool const stop = LABEL(__real_, END_STEP)(self, level);
  static int step = 0;
  ++step;
#ifdef M4_TRACE
  if (step == 10) {
    PMPI_Comm_rank(MPI_COMM_WORLD, &rank);
    Memory();
    active = true;
  } else if (active) {
    Memory();
    if (step == 14) {
      active = false;
      char name[64];
      std::snprintf(name, sizeof(name), "trace-%d.txt", rank);
      auto out = std::fopen(name, "w");
      if (!out)
        std::abort();
      auto const& t = totals;
      std::fprintf(
          out, "%zu %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld\n", peak,
          t.send, t.receive, t.send_calls, t.recv_calls, t.collective,
          t.collective_recv, t.alltoall, t.reductions, t.reduce_bytes, t.bcast);
      for (auto const& [f, k] : kernels) {
        Dl_info info{};
        cudaFuncAttributes attr{};
        Check(cudaFuncGetAttributes(&attr, f));
        if (!dladdr(f, &info))
          std::abort();
        std::fprintf(out, "%d %zu %llu %llu %s\n", attr.numRegs,
                     attr.localSizeBytes, k.calls, k.threads,
                     info.dli_sname ? info.dli_sname : "unknown");
      }
      std::fclose(out);
    }
  }
#else
  static int const width = [] {
    auto const* value = std::getenv("M4_WIDTH");
    int const n = value ? std::atoi(value) : 0;
    if (n <= 0 || n > 1000000)
      std::abort();
    return n;
  }();
  static double start;
  static double samples[5];
  if (step % width == 0 && step <= 6 * width) {
    Check(cudaDeviceSynchronize());
    auto const end = PMPI_Wtime();
    if (step > width)
      samples[step / width - 2] = (end - start) * 1000. / width;
    if (step == 6 * width) {
      int id;
      PMPI_Comm_rank(MPI_COMM_WORLD, &id);
      char name[64];
      std::snprintf(name, sizeof(name), "timer-%d.txt", id);
      auto out = std::fopen(name, "w");
      if (!out)
        std::abort();
      for (double ms : samples)
        std::fprintf(out, "%.9f\n", ms);
      std::fclose(out);
    } else {
      PMPI_Barrier(MPI_COMM_WORLD);
      start = PMPI_Wtime();
    }
  }
#endif
  return stop;
}
