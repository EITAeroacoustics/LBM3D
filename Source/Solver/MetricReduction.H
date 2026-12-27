#ifndef LBM3D_METRIC_REDUCTION_H_
#define LBM3D_METRIC_REDUCTION_H_

#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelReduce.H>

#include <mpi.h>

#include <cstddef>
#include <limits>

namespace lbm3d::detail {

// Diagnostics must stay in the active AMReX context, including split
// communicators. Use the same fatal transport error policy as AMReX.
template <class T> void ReduceMetrics(MPI_Op op, T* values, std::size_t count) {
  AMREX_ALWAYS_ASSERT(count <= std::numeric_limits<int>::max());
  auto const comm = amrex::ParallelContext::CommunicatorSub();
  int const n = static_cast<int>(count);
  if (op == MPI_SUM)
    amrex::ParallelAllReduce::Sum(values, n, comm);
  else if (op == MPI_MIN)
    amrex::ParallelAllReduce::Min(values, n, comm);
  else {
    AMREX_ALWAYS_ASSERT(op == MPI_MAX);
    amrex::ParallelAllReduce::Max(values, n, comm);
  }
}

template <class T, std::size_t N>
void ReduceMetrics(MPI_Op op, T (&values)[N]) {
  ReduceMetrics(op, values, N);
}

template <class T> void ReduceMetric(MPI_Op op, T& value) {
  ReduceMetrics(op, &value, 1);
}

} // namespace lbm3d::detail
#endif
