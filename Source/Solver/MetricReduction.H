#ifndef LBM3D_METRIC_REDUCTION_H_
#define LBM3D_METRIC_REDUCTION_H_

#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <cstddef>
#include <limits>

namespace lbm3d::detail {

// Diagnostics follow the active AMReX context. Keep the checked MPI call:
// ParallelAllReduce accepts a subcommunicator but does not check its result.
template <class T> void ReduceMetrics(MPI_Op op, T* values, std::size_t count) {
  AMREX_ALWAYS_ASSERT(count <= std::numeric_limits<int>::max());
  BL_MPI_REQUIRE(
      MPI_Allreduce(MPI_IN_PLACE, values, static_cast<int>(count),
                    amrex::ParallelDescriptor::Mpi_typemap<T>::type(), op,
                    amrex::ParallelContext::CommunicatorSub()));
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
