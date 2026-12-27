#ifndef LBM3D_POPULATION_MESSAGES_H_
#define LBM3D_POPULATION_MESSAGES_H_

#include "ArrayCapacity.H"
#include "Distribution.H"
#include <AMReX_GpuContainers.H>
#include <AMReX_ParallelContext.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace lbm3d::detail {

// Sizes are element counts for a fixed layout. D2H must finish before
// H2D reuses device. The two MPI operations may overlap on pinned memory.
template <class T> struct ExchangeStaging {
  amrex::Gpu::DeviceVector<T> device;
  amrex::Gpu::PinnedVector<T> send, receive;

  // Each direction retains its own high-water mark across all borrowers.
  // Check aligned byte lengths before converting signed MPI counts.
  bool Fits(amrex::Long outgoing, amrex::Long incoming) const {
    constexpr auto limit = ArrayCapacity::limit;
    auto bytes = [](auto const& buffer, amrex::Long n) {
      if (n < 0 ||
          static_cast<std::uintmax_t>(n) > ArrayCapacity::limit / sizeof(T))
        return ArrayCapacity::limit + 1;
      auto const count = static_cast<std::size_t>(n);
      return count <= buffer.capacity()
                 ? CapacityBytes(buffer)
                 : ArrayCapacity::VectorBytes(count, sizeof(T));
    };
    return bytes(device, std::max(outgoing, incoming)) <= limit &&
           ArrayCapacity::Sum(bytes(send, outgoing),
                              bytes(receive, incoming)) <= limit;
  }
  ArrayCapacity Capacity() const {
    return {0, CapacityBytes(send, receive), CapacityBytes(device)};
  }
  void Grow(amrex::Long outgoing, amrex::Long incoming) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(Fits(outgoing, incoming),
                                     "Exchange staging exceeds address range.");
    // Staging has no live contents between plans. Release an undersized
    // allocation before growing, avoiding a copy and overlapping allocations.
    auto grow = [](auto& buffer, std::size_t count) {
      if (count > buffer.size()) {
        if (count > buffer.capacity())
          std::decay_t<decltype(buffer)>{}.swap(buffer);
        buffer.resize(count, amrex::GrowthStrategy::Exact);
      }
    };
    grow(device, std::max(outgoing, incoming));
    grow(send, outgoing);
    grow(receive, incoming);
  }
  std::size_t DeviceBytes() const { return device.size() * sizeof(T); }
  std::size_t PinnedBytes() const {
    return (send.size() + receive.size()) * sizeof(T);
  }
};

// A fixed hierarchy executes exchanges serially. Keep the largest
// allocation for each purpose on its first level. Independent solvers
// retain their own buffers. Message lengths always belong to the plan.
class PopulationStaging {
  using Buffers = ExchangeStaging<Population>;
  Buffers owned;
  Buffers* borrowed = nullptr;

public:
  Buffers& Active() { return borrowed ? *borrowed : owned; }
  // Bind once during construction. All previous transfers must be complete.
  // Borrow the stable buffer object, never pointers into its resizable arrays.
  void Define(amrex::Long outgoing, amrex::Long incoming,
              PopulationStaging* owner) {
    if (!owner) {
      owned.Grow(outgoing, incoming);
      return;
    }
    AMREX_ALWAYS_ASSERT(!borrowed && !owner->borrowed && owner != this);
    borrowed = &owner->owned;
    borrowed->Grow(outgoing, incoming);
  }
  ArrayCapacity Capacity() const { return owned.Capacity(); }
  std::size_t DeviceBytes() const { return owned.DeviceBytes(); }
  std::size_t PinnedBytes() const { return owned.PinnedBytes(); }
};

enum class MessageDirection { Send, Receive };

// Build in peer order with the fixed layout. Keep global ranks so that each
// post uses the active AMReX subcommunicator, including nested contexts.
class PopulationMessages {
public:
  void Add(int rank, amrex::Long offset, amrex::Long length) {
    AMREX_ALWAYS_ASSERT(offset >= 0 && length >= 0 &&
                        length <=
                            std::numeric_limits<amrex::Long>::max() - offset);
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
