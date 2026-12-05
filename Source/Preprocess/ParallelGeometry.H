#ifndef LBM3D_PREPROCESS_PARALLEL_GEOMETRY_H_
#define LBM3D_PREPROCESS_PARALLEL_GEOMETRY_H_

#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace lbm3d::preprocess {

// Collective across the parent MPI communicator: call on every rank before
// rank-local work can return early or enter a different branch.
inline unsigned GeometryWorkerCount() {
  MPI_Comm node_comm;
  MPI_Comm_split_type(amrex::ParallelDescriptor::Communicator(),
                      MPI_COMM_TYPE_SHARED, amrex::ParallelDescriptor::MyProc(),
                      MPI_INFO_NULL, &node_comm);
  int local_ranks = 1;
  MPI_Comm_size(node_comm, &local_ranks);
  MPI_Comm_free(&node_comm);
  unsigned const hardware_threads =
      std::max(1u, std::thread::hardware_concurrency());
  return std::max(1u, hardware_threads / local_ranks);
}

template <typename Work>
void ParallelGeometry(std::size_t count, unsigned worker_limit, Work work) {
  unsigned const workers = std::min<unsigned>(count, worker_limit);
  std::atomic<std::size_t> next{0};
  std::mutex error_mutex;
  std::exception_ptr error;
  auto worker = [&] {
    try {
      while (true) {
        std::size_t const position = next.fetch_add(1);
        if (position >= count) {
          return;
        }
        work(position);
      }
    } catch (...) {
      std::lock_guard<std::mutex> lock(error_mutex);
      if (!error) {
        error = std::current_exception();
      }
    }
  };
  std::vector<std::thread> threads;
  for (unsigned i = 1; i < workers; ++i) {
    threads.emplace_back(worker);
  }
  worker();
  for (auto& thread : threads) {
    thread.join();
  }
  if (error) {
    std::rethrow_exception(error);
  }
}

} // namespace lbm3d::preprocess

#endif
