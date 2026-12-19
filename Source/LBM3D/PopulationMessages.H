#ifndef LBM3D_POPULATION_MESSAGES_H_
#define LBM3D_POPULATION_MESSAGES_H_

#include "Distribution.H"
#include <AMReX_GpuContainers.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <limits>
#include <vector>

namespace lbm3d::detail {

// Sizes are element counts for a fixed layout. D2H must finish before
// H2D reuses device. The two MPI operations may overlap on pinned memory.
template <class T> struct ExchangeStaging {
  amrex::Gpu::DeviceVector<T> device;
  amrex::Gpu::PinnedVector<T> send, receive;

  void Define(amrex::Long outgoing, amrex::Long incoming) {
    device.resize(std::max(outgoing, incoming));
    send.resize(outgoing);
    receive.resize(incoming);
  }
  std::size_t DeviceBytes() const { return device.size() * sizeof(T); }
  std::size_t PinnedBytes() const {
    return (send.size() + receive.size()) * sizeof(T);
  }
};

using PopulationStaging = ExchangeStaging<Population>;

enum class MessageDirection { Send, Receive };

// Build in peer order with the fixed layout. Keep global ranks so that each
// post uses the active AMReX subcommunicator, including nested contexts.
class PopulationMessages {
public:
  void Add(int rank, amrex::Long offset, amrex::Long length) {
    if (!length)
      return;
    ++m_peers;
    while (length > 0) {
      int const count = static_cast<int>(
          std::min<amrex::Long>(length, std::numeric_limits<int>::max()));
      m_chunks.push_back({offset, rank, count});
      offset += count;
      length -= count;
    }
  }
  std::size_t Size() const { return m_chunks.size(); }
  std::size_t Peers() const { return m_peers; }

  void Post(std::vector<amrex::ParallelDescriptor::Message>& requests,
            Population* buffer, int tag, MessageDirection direction) const {
    auto const comm = amrex::ParallelContext::CommunicatorSub();
    for (auto const& chunk : m_chunks) {
      int const rank = amrex::ParallelContext::global_to_local_rank(chunk.rank);
      auto* data = buffer + chunk.offset;
      requests.push_back(direction == MessageDirection::Send
                             ? amrex::ParallelDescriptor::Asend(
                                   data, chunk.count, rank, tag, comm)
                             : amrex::ParallelDescriptor::Arecv(
                                   data, chunk.count, rank, tag, comm));
    }
  }

private:
  struct Chunk {
    amrex::Long offset;
    int rank, count;
  };
  std::vector<Chunk> m_chunks;
  std::size_t m_peers = 0;
};

} // namespace lbm3d::detail
#endif
