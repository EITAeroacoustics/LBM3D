#ifndef LBM3D_PEER_LAYOUT_H_
#define LBM3D_PEER_LAYOUT_H_

#include <AMReX_BLassert.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_NonLocalBC.H>
#include <cstring>
#include <type_traits>

#include <cstddef>
#include <limits>
#include <span>
#include <vector>

namespace lbm3d::peer_layout {

// Uniform metadata exchange in full-case rank order. The AMReX
// communication arena exposes bytes, not necessarily aligned T objects.
// Prepare before the collective so callers can coordinate allocation errors.
template <class T> class CountBlocks {
  static_assert(std::is_integral_v<T>);
  amrex::NonLocalBC::CommData outgoing, incoming;
  std::size_t block = 0;

public:
  void Prepare(int width = 1) {
    AMREX_ALWAYS_ASSERT(width == 1 || width == 2);
    AMREX_ALWAYS_ASSERT(amrex::The_Comms_Arena()->isHostAccessible());
    block = width * sizeof(T);
    for (auto* data : {&outgoing, &incoming})
      amrex::NonLocalBC::PrepareCommBuffersUniform(
          *data, {}, 1, sizeof(T), block,
          amrex::ParallelDescriptor::Communicator());
  }
  void Set(std::size_t rank, T const* counts) {
    std::memcpy(outgoing.the_data.get() + rank * block, counts, block);
  }
  void Exchange() {
    amrex::NonLocalBC::Alltoall(outgoing, incoming, block,
                                amrex::ParallelDescriptor::Communicator());
  }
  void Get(std::size_t rank, T* counts) const {
    std::memcpy(counts, incoming.the_data.get() + rank * block, block);
  }
};

inline void ExchangeCounts(std::span<int const> send, std::span<int> receive) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      send.size() == std::size_t(amrex::ParallelDescriptor::NProcs()) &&
          receive.size() == send.size(),
      "MPI count exchange requires one slot per rank.");
  CountBlocks<int> counts;
  counts.Prepare();
  for (std::size_t i = 0; i < send.size(); ++i)
    counts.Set(i, &send[i]);
  counts.Exchange();
  for (std::size_t i = 0; i < receive.size(); ++i)
    counts.Get(i, &receive[i]);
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
