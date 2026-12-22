#ifndef LBM3D_PEER_COUNTS_H_
#define LBM3D_PEER_COUNTS_H_

#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cstddef>
#include <vector>

namespace lbm3d {

// Visit the same symmetric peers twice, including zero counts. Each visit
// supplies (rank, outgoing, incoming) with stable storage for width counts.
// Reserve all requests before posting. Even idle ranks consume one tag.
template <typename ForEach>
void ExchangePeerCounts(std::size_t remote_count, int width, ForEach for_each) {
  namespace pd = amrex::ParallelDescriptor;
  std::vector<pd::Message> requests;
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
}

} // namespace lbm3d
#endif
