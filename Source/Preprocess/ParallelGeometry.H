#ifndef LBM3D_PREPROCESS_PARALLEL_GEOMETRY_H_
#define LBM3D_PREPROCESS_PARALLEL_GEOMETRY_H_

#include <AMReX_OpenMP.H>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>

namespace lbm3d::preprocess {

inline unsigned GeometryWorkerCount() {
  return static_cast<unsigned>(amrex::OpenMP::get_max_threads());
}

template <typename Work>
void ParallelGeometry(std::size_t count, unsigned worker_limit, Work work) {
  if (count == 0) {
    return;
  }
  unsigned const workers =
      static_cast<unsigned>(std::min<std::size_t>(count, worker_limit));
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
}

} // namespace lbm3d::preprocess

#endif
