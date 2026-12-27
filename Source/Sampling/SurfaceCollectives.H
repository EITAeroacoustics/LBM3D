#ifndef LBM3D_SURFACE_COLLECTIVES_H_
#define LBM3D_SURFACE_COLLECTIVES_H_

#include <ArchiveCollectives.H>
#include <PeerCounts.H>
#include <PeerExchange.H>
#include <PeerPayload.H>
#include <vector>
#include <AMReX_Vector.H>
#include <cstdint>
#include <span>

namespace lbm3d::surface {

// A remote rank can request support or geometry even when we request
// nothing from it. Exchange exactly one count per rank, including zeros.
template <class Count>
inline void ExchangeSurfaceCounts(std::vector<Count> const& send,
                                  std::vector<Count>& receive) {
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

// Compact on whole peer ranges first. Split only the final static wire
// plan, preserving sender order and the four-value record boundaries.
inline void ReserveSurfaceExchange(PeerExchange& plan) {
  using Chunks = PeerChunks<double>;
  static_assert(Chunks::Width % 4 == 0);
  for (auto* ranges : {&plan.receives, &plan.sends}) {
    std::size_t n = 0;
    for (auto p : *ranges)
      n += Chunks{std::size_t(p.count)}.Count();
    if (n == ranges->size())
      continue;
    std::vector<PeerExchange::Peer> split;
    split.reserve(n);
    for (auto p : *ranges)
      Chunks{std::size_t(p.count)}.ForEach([&](std::size_t offset, int count) {
        split.push_back({p.rank, p.offset + int(offset), count});
      });
    *ranges = std::move(split);
  }
  plan.Reserve();
}

inline constexpr int SurfaceDigestBatch = case_io::DigestBatch;
inline void ReduceSurfaceXor(std::span<std::uint64_t> words) {
  case_io::ReduceXor(words);
}
} // namespace lbm3d::surface
#endif
