#ifndef LBM3D_IBM_MPI_OFFSETS_H_
#define LBM3D_IBM_MPI_OFFSETS_H_

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <cstddef>
#include <limits>
#include <vector>

namespace lbm3d::ibm::detail {

inline void RequireAllRanks(bool local_valid, char const* message) {
  int invalid = !local_valid;
  amrex::ParallelDescriptor::ReduceIntMax(invalid);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(invalid == 0, message);
}

// Callers build nondecreasing prefix offsets. MPI_Alltoallv uses int counts
// and displacements, so the scaled total must also fit in int.
inline void CheckMpiOffsets(std::vector<int> const& offsets, int stride) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      stride > 0 && offsets.back() <= std::numeric_limits<int>::max() / stride,
      "IBM MPI exchange exceeds the int count or displacement range.");
}

inline std::vector<int> MpiCounts(std::vector<int> const& offsets, int stride) {
  CheckMpiOffsets(offsets, stride);
  std::vector<int> counts(offsets.size() - 1);
  for (std::size_t rank = 0; rank < counts.size(); ++rank) {
    counts[rank] = stride * (offsets[rank + 1] - offsets[rank]);
  }
  return counts;
}

inline std::vector<int> MpiDisplacements(std::vector<int> const& offsets,
                                         int stride) {
  CheckMpiOffsets(offsets, stride);
  std::vector<int> displacements(offsets.size() - 1);
  for (std::size_t rank = 0; rank < displacements.size(); ++rank) {
    displacements[rank] = stride * offsets[rank];
  }
  return displacements;
}

} // namespace lbm3d::ibm::detail

#endif
