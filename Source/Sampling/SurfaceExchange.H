#ifndef LBM3D_SURFACE_EXCHANGE_H_
#define LBM3D_SURFACE_EXCHANGE_H_

#include <AMReX_ParallelDescriptor.H>
#include <vector>

namespace lbm3d::surface {

// Static remote ranges in doubles. One frame in flight per plan. All ranks
// begin in the same order, including idle ranks. The caller owns both buffers
// until the corresponding wait and may work on disjoint local rows meanwhile.
struct SurfaceExchange {
  struct Peer {
    int rank, offset, count;
  };
  std::vector<Peer> receives, sends;
  std::vector<amrex::ParallelDescriptor::Message> messages;

  void Reserve() { messages.reserve(receives.size() + sends.size()); }

  int Begin(double* incoming) {
    namespace pd = amrex::ParallelDescriptor;
    int const tag = pd::SeqNum();
    messages.clear();
    for (auto p : receives)
      messages.push_back(pd::Arecv(incoming + p.offset, p.count, p.rank, tag,
                                   pd::Communicator()));
    return tag;
  }

  // Geometry plans already own a separate packet per peer.
  template <class Buffer> void SendPackets(Buffer buffer, int tag) {
    namespace pd = amrex::ParallelDescriptor;
    for (auto p : sends)
      messages.push_back(
          pd::Asend(buffer(p), p.count, p.rank, tag, pd::Communicator()));
  }

  void Send(double const* outgoing, int tag) {
    SendPackets([outgoing](Peer p) { return outgoing + p.offset; }, tag);
  }

  void WaitReceives() {
    for (std::size_t i = 0; i < receives.size(); ++i)
      messages[i].wait();
  }

  void WaitSends() {
    for (std::size_t i = receives.size(); i < messages.size(); ++i)
      messages[i].wait();
  }
};

} // namespace lbm3d::surface
#endif
