#ifndef LBM3D_PREPROCESS_PARALLEL_GEOMETRY_H_
#define LBM3D_PREPROCESS_PARALLEL_GEOMETRY_H_

#include <AMReX_ParallelDescriptor.H>

#ifdef AMREX_USE_GPU
#include <mpi.h>
#ifdef __linux__
#include <sched.h>
#endif
#else
#include <omp.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#ifdef AMREX_USE_GPU
#include <thread>
#include <vector>
#endif

namespace lbm3d::preprocess {

inline unsigned GeometryWorkerCount() {
#ifdef AMREX_USE_GPU
  // Share host threads among ranks on the same node.
  MPI_Comm node_comm;
  MPI_Comm_split_type(amrex::ParallelDescriptor::Communicator(),
                      MPI_COMM_TYPE_SHARED, amrex::ParallelDescriptor::MyProc(),
                      MPI_INFO_NULL, &node_comm);
  int local_ranks = 1;
  MPI_Comm_size(node_comm, &local_ranks);
  MPI_Comm_free(&node_comm);
  unsigned const hardware_threads =
      std::max(1u, std::thread::hardware_concurrency());
  unsigned workers = std::max(1u, hardware_threads / local_ranks);
#ifdef __linux__
  // MPI may bind this rank to fewer CPUs than the node-wide count.
  cpu_set_t allowed_cpus;
  CPU_ZERO(&allowed_cpus);
  if (sched_getaffinity(0, sizeof(allowed_cpus), &allowed_cpus) == 0) {
    workers =
        std::min(workers, static_cast<unsigned>(CPU_COUNT(&allowed_cpus)));
  }
#endif
  return std::max(1u, workers);
#else
  return static_cast<unsigned>(std::max(1, omp_get_max_threads()));
#endif
}

template <typename Work>
void ParallelGeometry(std::size_t count, unsigned worker_limit, Work work) {
#ifdef AMREX_USE_GPU
  unsigned const workers = std::min<unsigned>(count, worker_limit);
  std::atomic<std::size_t> next{0};
  std::atomic<bool> failed{false};
  std::mutex error_mutex;
  std::exception_ptr error;
  auto worker = [&] {
    try {
      while (!failed.load(std::memory_order_relaxed)) {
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
        failed.store(true, std::memory_order_relaxed);
      }
    }
  };
  std::vector<std::thread> threads;
  try {
    for (unsigned i = 1; i < workers; ++i) {
      threads.emplace_back(worker);
    }
  } catch (...) {
    failed.store(true, std::memory_order_relaxed);
    for (auto& thread : threads) {
      thread.join();
    }
    throw;
  }
  worker();
  for (auto& thread : threads) {
    thread.join();
  }
  if (error) {
    std::rethrow_exception(error);
  }
#else
  if (count == 0) {
    return;
  }
  unsigned const workers = std::min<unsigned>(count, worker_limit);
  std::atomic<bool> failed{false};
  std::mutex error_mutex;
  std::exception_ptr error;
#pragma omp parallel for num_threads(workers) schedule(dynamic)
  for (std::size_t position = 0; position < count; ++position) {
    if (failed.load(std::memory_order_relaxed)) {
      continue;
    }
    try {
      work(position);
    } catch (...) {
      std::lock_guard<std::mutex> lock(error_mutex);
      if (!error) {
        error = std::current_exception();
        failed.store(true, std::memory_order_relaxed);
      }
    }
  }
  if (error) {
    std::rethrow_exception(error);
  }
#endif
}

} // namespace lbm3d::preprocess

#endif
