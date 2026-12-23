#ifndef LBM3D_MASS_REDUCTION_H_
#define LBM3D_MASS_REDUCTION_H_

#include <AMReX_ParallelDescriptor.H>
#include <array>
#include <cstddef>
#include <limits>

namespace lbm3d::detail {

// The case partition owns the lattice, open links and immersed volume.
// All AMReX ranks participate, including empty ranks and ranks currently
// inside a diagnostic subcontext. Keep fixed widths tied to the storage.
inline void SumCaseIntegral(amrex::Real& value) {
  amrex::ParallelDescriptor::ReduceRealSum(value);
}

template <std::size_t N>
void SumCaseIntegral(std::array<amrex::Real, N>& values) {
  static_assert(N > 0 && N <= std::numeric_limits<int>::max());
  amrex::ParallelDescriptor::ReduceRealSum(values.data(), static_cast<int>(N));
}

} // namespace lbm3d::detail
#endif
