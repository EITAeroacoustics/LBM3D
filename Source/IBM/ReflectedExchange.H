#ifndef LBM3D_IBM_REFLECTED_EXCHANGE_H_
#define LBM3D_IBM_REFLECTED_EXCHANGE_H_

#include "ReflectedStorage.H"
#include "MpiOffsets.H"
#include <MpiProfile.H>
#include <PeerExchange.H>
#include <PopulationMessages.H>
#include <algorithm>

namespace lbm3d::ibm::detail {

// Rank offsets come from the static owner exchange on Communicator().
// One in-flight transfer per plan. Borrow pinned buffers only through Finish.
class ReflectedExchange {
  PeerExchange peers;
  int tag = 0;

  static void Bind(std::vector<PeerExchange::Peer>& ranges,
                   std::vector<int> const& offsets) {
    CheckMpiOffsets(offsets, 1);
    for (std::size_t r = 0; r + 1 < offsets.size(); ++r) {
      int count = offsets[r + 1] - offsets[r];
      if (count)
        ranges.push_back({static_cast<int>(r), offsets[r], count});
    }
  }

public:
  void Define(std::vector<int> const& outgoing,
              std::vector<int> const& incoming,
              lbm3d::detail::ExchangeStaging<double>& buffers) {
    Bind(peers.sends, outgoing);
    Bind(peers.receives, incoming);
    peers.Reserve();
    // Serialized plans may share capacity. Their message spans stay private.
    buffers.Define(
        std::max(buffers.send.size(), std::size_t(outgoing.back())),
        std::max(buffers.receive.size(), std::size_t(incoming.back())));
  }

  void AddStorage(ReflectedStorage& bytes) const {
    bytes.host += PayloadBytes(peers.sends, peers.receives, peers.messages);
  }

  std::size_t SendPeers() const { return peers.sends.size(); }
  std::size_t ReceivePeers() const { return peers.receives.size(); }
  int MaxSendCount() const {
    int peak = 0;
    for (auto const& peer : peers.sends)
      peak = std::max(peak, peer.count);
    return peak;
  }

  void Begin(double* incoming) { tag = peers.Begin(incoming); }

  void Finish(double* outgoing) {
    peers.Send(outgoing, tag);
    profile::HostTimer const wait(&profile::Metrics::ibm_wait_s);
    peers.WaitReceives();
    peers.WaitSends();
  }
};
} // namespace lbm3d::ibm::detail
#endif
