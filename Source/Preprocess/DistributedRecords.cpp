#include "DistributedRecords.H"
#include <PeerCounts.H>
#include <PeerPayload.H>

#include <AMReX.H>
#include <AMReX_NonLocalBC.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <new>
#include <utility>

namespace lbm3d::preprocess {
namespace pd = amrex::ParallelDescriptor;

ReceivedByteChunks GatherByteChunks(RecordBuffer&& payload, int root) {
  AMREX_ALWAYS_ASSERT(root >= 0 && root < pd::NProcs());
  int const rank = pd::MyProc();
  // The root uses rank order. Leaves only need the root and their own slot.
  std::vector<int> peers;
  if (rank != root)
    peers = {std::min(rank, root), std::max(rank, root)};
  RecordExchangeWorkspace exchange(std::move(peers));

  // All ranks supply known counts so only the chunked payload needs a tag.
  // Leaves receive nothing, including from themselves.
  RecordCounts incoming(exchange.Slots());
  if (rank != root)
    std::fill(incoming.begin(), incoming.end(), 0);
  std::uint64_t bytes = payload.size();
  pd::Gather(&bytes, 1, incoming.data(), 1, root);
  RecordBuffers outgoing(exchange.Slots());
  outgoing[exchange.Slot(root)] = std::move(payload);
  return exchange.Exchange(std::move(outgoing), incoming);
}

RecordExchangePlan::RecordExchangePlan(std::vector<int> peers)
    : slots_(pd::NProcs()) {
  if (!peers.empty()) {
    AMREX_ALWAYS_ASSERT(peers.front() >= 0 && peers.back() < slots_ &&
                        std::is_sorted(peers.begin(), peers.end()) &&
                        std::adjacent_find(peers.begin(), peers.end()) ==
                            peers.end());
    slots_ = static_cast<int>(peers.size());
    peers_ = std::make_shared<std::vector<int> const>(std::move(peers));
  }
  self_ = Slot(pd::MyProc());
}

int RecordExchangePlan::Slot(int peer) const {
  if (!peers_)
    return peer;
  auto const it = std::lower_bound(peers_->begin(), peers_->end(), peer);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(it != peers_->end() && *it == peer,
                                   "Missing distributed transport peer.");
  return static_cast<int>(it - peers_->begin());
}

template <class Visit>
void RecordExchangeWorkspace::DiscoverCounts(RecordBuffers const& first,
                                             RecordBuffers const* second,
                                             Visit visit) {
  int const width = second ? 2 : 1;
  if (!plan_.Sparse()) {
    // Facet hashes may target any rank. Every destination has one uniform
    // block, including self and empty ranks. No FAB copy tags are needed.
    namespace nlb = amrex::NonLocalBC;
    auto const comm = pd::Communicator();
    auto const block = width * sizeof(std::uint64_t);
    nlb::CommData send, receive;
    for (auto* data : {&send, &receive})
      nlb::PrepareCommBuffersUniform(*data, {}, 1, sizeof(std::uint64_t), block,
                                     comm);
    // The arena exposes bytes. Do not assume typed storage or alignment.
    for (std::size_t i = 0; i < first.size(); ++i) {
      std::uint64_t const counts[]{first[i].size(),
                                   second ? (*second)[i].size() : 0};
      std::memcpy(send.the_data.get() + i * block, counts, block);
    }
    nlb::Alltoall(send, receive, block, comm);
    for (std::size_t i = 0; i < first.size(); ++i) {
      std::uint64_t counts[2]{};
      std::memcpy(counts, receive.the_data.get() + i * block, block);
      visit(i, counts[0], counts[1]);
    }
    return;
  }
  send_.resize(first.size() * width, amrex::GrowthStrategy::Exact);
  for (std::size_t slot = 0; slot < first.size(); ++slot) {
    send_[width * slot] = first[slot].size();
    if (second)
      send_[width * slot + 1] = (*second)[slot].size();
  }
  receive_.resize(send_.size(), amrex::GrowthStrategy::Exact);
  ExchangePeerCounts(first.size() - 1, width, requests_, [&](auto post) {
    for (std::size_t slot = 0; slot < first.size(); ++slot)
      post(plan_.Rank(slot), send_.data() + width * slot,
           receive_.data() + width * slot);
  });
  for (std::size_t i = 0; i < first.size(); ++i)
    visit(i, receive_[width * i], second ? receive_[width * i + 1] : 0);
}

std::pair<RecordCounts, RecordCounts>
RecordExchangeWorkspace::PairedReceiveCounts(RecordBuffers const& first,
                                             RecordBuffers const& second) try {
  AMREX_ALWAYS_ASSERT(first.size() == static_cast<std::size_t>(Slots()) &&
                      second.size() == first.size());
  if (pd::NProcs() == 1)
    return {};
  RecordCounts a(first.size()), b(first.size());
  DiscoverCounts(first, &second, [&](std::size_t slot, auto x, auto y) {
    a[slot] = x;
    b[slot] = y;
  });
  return {std::move(a), std::move(b)};
} catch (std::bad_alloc const&) {
  amrex::Abort("Insufficient host memory for distributed record counts.");
  throw;
}

ReceivedByteChunks
RecordExchangeWorkspace::Exchange(RecordBuffers&& outgoing,
                                  RecordCounts const& known) try {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      outgoing.size() == static_cast<std::size_t>(Slots()),
      "Distributed transport needs one outgoing buffer per peer.");
  int const self = plan_.Self();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      known.empty() || (known.size() == outgoing.size() &&
                        known[self] == outgoing[self].size()),
      "Invalid distributed transport receive counts.");
  ReceivedByteChunks received{{}, std::move(offsets_), plan_};
  received.offsets.resize(outgoing.size() + 1, amrex::GrowthStrategy::Exact);
  received.offsets[0] = 0;
  if (pd::NProcs() == 1) {
    received.offsets[1] = outgoing.front().size();
    received.bytes = std::move(outgoing.front());
    outgoing.clear();
    return received;
  }
  auto add_sender = [&](std::size_t peer, std::uint64_t incoming_bytes,
                        std::uint64_t) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        incoming_bytes <= MaxRecordBytes - received.offsets[peer],
        "Distributed transport receive exceeds host vector capacity.");
    auto const incoming = static_cast<std::size_t>(incoming_bytes);
    received.offsets[peer + 1] = received.offsets[peer] + incoming;
  };
  if (known.empty())
    DiscoverCounts(outgoing, nullptr, add_sender);
  else
    for (std::size_t i = 0; i < known.size(); ++i)
      add_sender(i, known[i], 0);

  // An exact self interval can supply the entire receive buffer. Remote
  // sends still use this round's tag and must complete before we return.
  auto& local = outgoing[self];
  auto const total = received.offsets.back();
  bool const transfer =
      total != 0 && total == local.size() && total == local.capacity();
  if (transfer)
    received.bytes = std::move(local);
  else
    received.bytes.resize(total, amrex::GrowthStrategy::Exact);
  ExchangePeerPayloads(received.bytes.data(), requests_, [&](auto visit) {
    for (int slot = 0; slot < Slots(); ++slot) {
      auto const first = received.offsets[slot];
      auto const& packet = outgoing[slot];
      visit(plan_.Rank(slot), packet.data(),
            transfer && slot == self ? 0 : packet.size(), first,
            received.offsets[slot + 1] - first);
    }
  });
  outgoing.clear();
  return received;
} catch (std::bad_alloc const&) {
  // A peer may already be waiting for this rank. Do not return locally.
  amrex::Abort("Insufficient host memory for distributed record exchange.");
  throw;
}

} // namespace lbm3d::preprocess
