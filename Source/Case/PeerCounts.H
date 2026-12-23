#ifndef LBM3D_PEER_COUNTS_H_
#define LBM3D_PEER_COUNTS_H_

#include <AMReX_BLassert.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cstddef>
#include <vector>

namespace lbm3d {

// Visit the same symmetric peers twice, including zero counts. Each visit
// supplies (rank, outgoing, incoming) with stable storage for width counts.
// Reserve all requests before posting. Even idle ranks consume one tag.
// Borrow an empty request list until all counts arrive. The next payload
// can reuse its capacity without inheriting any outstanding operations.
template <typename Requests, typename ForEach>
void ExchangePeerCounts(std::size_t remote_count, int width, Requests& requests,
                        ForEach&& for_each) {
  namespace pd = amrex::ParallelDescriptor;
  AMREX_ASSERT(requests.empty());
  requests.reserve(2 * remote_count);
  auto const comm = pd::Communicator();
  int const self = pd::MyProc();
  int const tag = pd::SeqNum();
  for_each([&](int peer, auto* outgoing, auto* incoming) {
    if (peer == self)
      std::copy_n(outgoing, width, incoming);
    else
      requests.push_back(pd::Arecv(incoming, width, peer, tag, comm));
  });
  for_each([&](int peer, auto* outgoing, auto*) {
    if (peer != self)
      requests.push_back(pd::Asend(outgoing, width, peer, tag, comm));
  });
  for (auto& request : requests)
    request.wait();
  requests.clear();
}

template <typename ForEach>
void ExchangePeerCounts(std::size_t remote_count, int width, ForEach for_each) {
  std::vector<amrex::ParallelDescriptor::Message> requests;
  ExchangePeerCounts(remote_count, width, requests, for_each);
}

} // namespace lbm3d
#endif
