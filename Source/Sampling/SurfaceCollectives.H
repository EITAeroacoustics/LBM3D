#ifndef LBM3D_SURFACE_COLLECTIVES_H_
#define LBM3D_SURFACE_COLLECTIVES_H_

#include <ArchiveCollectives.H>
#include <PeerCounts.H>
#include <AMReX_Vector.H>
#include <cstdint>
#include <span>

namespace lbm3d::surface {

// A remote rank can request support or geometry even when we request
// nothing from it. Exchange exactly one count per rank, including zeros.
inline void ExchangeSurfaceCounts(std::span<int const> send,
                                  std::span<int> receive) {
  namespace pd = amrex::ParallelDescriptor;
  int const ranks = pd::NProcs();
  AMREX_ALWAYS_ASSERT(send.size() == std::size_t(ranks) &&
                      receive.size() == send.size());
  amrex::Vector<pd::Message> requests;
  ExchangePeerCounts(ranks - 1, 1, requests, [&](auto visit) {
    for (int r = 0; r < ranks; ++r)
      visit(r, send.data() + r, receive.data() + r);
  });
}

inline constexpr int SurfaceDigestBatch = case_io::DigestBatch;
inline void ReduceSurfaceXor(std::span<std::uint64_t> words) {
  case_io::ReduceXor(words);
}
} // namespace lbm3d::surface
#endif
