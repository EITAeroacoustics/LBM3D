#ifndef LBM3D_PEER_LAYOUT_H_
#define LBM3D_PEER_LAYOUT_H_

#include <AMReX_BLassert.H>
#include <AMReX_ParallelDescriptor.H>
#include <mpi.h>

#include <cstddef>
#include <limits>
#include <span>
#include <vector>

namespace lbm3d::peer_layout {

// Dense initialization plans use global AMReX rank order, including self
// and empty peers. Each slot counts records before payload scaling.
inline void ExchangeCounts(std::span<int const> send, std::span<int> receive) {
  namespace pd = amrex::ParallelDescriptor;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      send.size() == std::size_t(pd::NProcs()) && receive.size() == send.size(),
      "MPI count exchange requires one slot per rank.");
  BL_MPI_REQUIRE(MPI_Alltoall(send.data(), 1, MPI_INT, receive.data(), 1,
                              MPI_INT, pd::Communicator()));
}

// Both prefix and count are in records. Bound the sum in MPI datatype
// elements before either the addition or the multiplication.
constexpr bool Fits(int prefix, int count, int width) {
  return width > 0 && prefix >= 0 && count >= 0 &&
         count <= std::numeric_limits<int>::max() / width - prefix;
}

// Convert counts in place. Positions and the returned span are in elements.
inline int ScaleCounts(std::span<int> counts, std::vector<int>& positions,
                       int width) {
  AMREX_ALWAYS_ASSERT(width > 0);
  positions.resize(counts.size());
  int prefix = 0;
  for (std::size_t r = 0; r < counts.size(); ++r) {
    int const n = counts[r];
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(Fits(prefix, n, width),
                                     "MPI count or displacement out of range.");
    positions[r] = prefix * width;
    counts[r] = n * width;
    prefix += n;
  }
  return prefix * width;
}

} // namespace lbm3d::peer_layout
#endif
