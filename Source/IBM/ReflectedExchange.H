#ifndef LBM3D_IBM_REFLECTED_EXCHANGE_H_
#define LBM3D_IBM_REFLECTED_EXCHANGE_H_

#include "ReflectedStorage.H"
#include "MpiOffsets.H"
#include <MpiProfile.H>
#include <AMReX_ParallelDescriptor.H>
#include <algorithm>

namespace lbm3d::ibm::detail {

// Rank offsets come from the static owner exchange on Communicator().
// One in-flight transfer per plan. Borrow pinned buffers only through Finish.
class ReflectedExchange {
  struct Range {
    int rank, offset, count;
  };
  std::vector<Range> send, receive;
  std::vector<amrex::ParallelDescriptor::Message> requests;
  int tag = 0;

  static void Bind(std::vector<Range>& peers, std::vector<int> const& offsets) {
    CheckMpiOffsets(offsets, 1);
    for (std::size_t r = 0; r + 1 < offsets.size(); ++r) {
      int count = offsets[r + 1] - offsets[r];
      if (count)
        peers.push_back({static_cast<int>(r), offsets[r], count});
    }
  }

public:
  void Define(std::vector<int> const& outgoing,
              std::vector<int> const& incoming) {
    Bind(send, outgoing);
    Bind(receive, incoming);
    requests.reserve(receive.size() + send.size());
  }

  void AddStorage(ReflectedStorage& bytes) const {
    bytes.host += PayloadBytes(send, receive, requests);
  }

  std::size_t SendPeers() const { return send.size(); }
  std::size_t ReceivePeers() const { return receive.size(); }
  int MaxSendCount() const {
    int peak = 0;
    for (auto const& peer : send)
      peak = std::max(peak, peer.count);
    return peak;
  }

  void Begin(double* incoming) {
    namespace pd = amrex::ParallelDescriptor;
    // Empty ranks must advance the tag sequence as well.
    tag = pd::SeqNum();
    requests.clear();
    for (auto p : receive)
      requests.push_back(pd::Arecv(incoming + p.offset, p.count, p.rank, tag,
                                   pd::Communicator()));
  }

  void Finish(double* outgoing) {
    namespace pd = amrex::ParallelDescriptor;
    for (auto p : send)
      requests.push_back(pd::Asend(outgoing + p.offset, p.count, p.rank, tag,
                                   pd::Communicator()));
    profile::HostTimer const wait(&profile::Metrics::ibm_wait_s);
    for (auto& request : requests)
      request.wait();
  }
};
} // namespace lbm3d::ibm::detail
#endif
