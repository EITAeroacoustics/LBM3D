#include "DistributedRecords.H"
#include <PeerCounts.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <cstdint>
#include <new>
#include <utility>

namespace lbm3d::preprocess {
namespace pd = amrex::ParallelDescriptor;

RecordExchangeWorkspace::RecordExchangeWorkspace(std::vector<int> peers)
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

int RecordExchangeWorkspace::Slot(int peer) {
  if (!peers_)
    return peer;
  if ((*peers_)[last_] != peer) {
    auto const it = std::lower_bound(peers_->begin(), peers_->end(), peer);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(it != peers_->end() && *it == peer,
                                     "Missing distributed transport peer.");
    last_ = static_cast<int>(it - peers_->begin());
  }
  return last_;
}

void RecordExchangeWorkspace::DiscoverCounts(RecordBuffers const& first,
                                             RecordBuffers const* second) {
  int const width = second ? 2 : 1;
  send_.resize(first.size() * width, amrex::GrowthStrategy::Exact);
  for (std::size_t slot = 0; slot < first.size(); ++slot) {
    send_[width * slot] = first[slot].size();
    if (second)
      send_[width * slot + 1] = (*second)[slot].size();
  }
  receive_.resize(send_.size(), amrex::GrowthStrategy::Exact);
  if (!peers_) {
    auto const comm = pd::Communicator();
    // Facet hashes may target any rank, including an otherwise empty one.
    BL_MPI_REQUIRE(MPI_Alltoall(send_.data(), width, MPI_UINT64_T,
                                receive_.data(), width, MPI_UINT64_T, comm));
    return;
  }
  ExchangePeerCounts(peers_->size() - 1, width, requests_, [&](auto visit) {
    for (std::size_t slot = 0; slot < peers_->size(); ++slot)
      visit((*peers_)[slot], send_.data() + width * slot,
            receive_.data() + width * slot);
  });
}

std::pair<RecordCounts, RecordCounts>
RecordExchangeWorkspace::PairedReceiveCounts(RecordBuffers const& first,
                                             RecordBuffers const& second) try {
  AMREX_ALWAYS_ASSERT(first.size() == static_cast<std::size_t>(slots_) &&
                      second.size() == first.size());
  if (pd::NProcs() == 1)
    return {};
  DiscoverCounts(first, &second);
  RecordCounts a(first.size()), b(first.size());
  for (std::size_t slot = 0; slot < first.size(); ++slot) {
    a[slot] = receive_[2 * slot];
    b[slot] = receive_[2 * slot + 1];
  }
  return {std::move(a), std::move(b)};
} catch (std::bad_alloc const&) {
  amrex::Abort("Insufficient host memory for distributed record counts.");
  throw;
}

ReceivedByteChunks
RecordExchangeWorkspace::Exchange(RecordBuffers&& outgoing,
                                  RecordCounts const& known) try {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      outgoing.size() == static_cast<std::size_t>(slots_),
      "Distributed transport needs one outgoing buffer per peer.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      known.empty() || (known.size() == outgoing.size() &&
                        known[self_] == outgoing[self_].size()),
      "Invalid distributed transport receive counts.");
  ReceivedByteChunks received{{}, std::move(offsets_), peers_};
  received.offsets.resize(outgoing.size() + 1, amrex::GrowthStrategy::Exact);
  received.offsets[0] = 0;
  if (pd::NProcs() == 1) {
    received.offsets[1] = outgoing.front().size();
    received.bytes = std::move(outgoing.front());
    outgoing.clear();
    return received;
  }
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  if (known.empty())
    DiscoverCounts(outgoing);
  auto const& receive_counts = known.empty() ? receive_ : known;
  // No allocation may invalidate the request list or unwind the byte buffers
  // while an MPI operation still owns them.
  constexpr std::size_t chunk_bytes = 16 * 1024 * 1024;
  int const message_tag = pd::SeqNum();
  AMREX_ASSERT(requests_.empty());
  std::size_t request_count = 0;
  for (int peer = 0; peer < slots_; ++peer) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        receive_counts[peer] <= MaxRecordBytes - received.offsets[peer],
        "Distributed transport receive exceeds host vector capacity.");
    if (peer != self_) {
      std::uint64_t const sent = outgoing[peer].size();
      for (auto bytes : {sent, receive_counts[peer]}) {
        auto const chunks = bytes / chunk_bytes + (bytes % chunk_bytes != 0);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            chunks <= requests_.max_size() - request_count,
            "Distributed transport exceeds MPI request storage capacity.");
        request_count += chunks;
      }
    }
    received.offsets[peer + 1] =
        received.offsets[peer] + static_cast<std::size_t>(receive_counts[peer]);
  }
  requests_.reserve(request_count);
  // An exact self interval can supply the entire receive buffer. Remote
  // sends still use this round's tag and must complete before we return.
  auto& local = outgoing[self_];
  auto const total = received.offsets.back();
  bool const transfer =
      total != 0 && total == local.size() && total == local.capacity();
  if (transfer)
    received.bytes = std::move(local);
  else
    received.bytes.resize(total, amrex::GrowthStrategy::Exact);
  for (int sender = 0; sender < slots_; ++sender) {
    if (sender == self_) {
      continue;
    }
    for (std::size_t position = 0; position < receive_counts[sender];
         position += chunk_bytes) {
      int const count = static_cast<int>(std::min<std::size_t>(
          chunk_bytes, receive_counts[sender] - position));
      requests_.push_back(
          pd::Arecv(received.bytes.data() + received.offsets[sender] + position,
                    count, Rank(sender), message_tag, comm));
    }
  }
  for (int destination = 0; destination < slots_; ++destination) {
    if (destination == self_) {
      continue;
    }
    auto const size = outgoing[destination].size();
    for (std::size_t position = 0; position < size; position += chunk_bytes) {
      int const count =
          static_cast<int>(std::min<std::size_t>(chunk_bytes, size - position));
      requests_.push_back(pd::Asend(outgoing[destination].data() + position,
                                    count, Rank(destination), message_tag,
                                    comm));
    }
  }
  // The self interval is disjoint from every posted receive.
  if (!transfer && !local.empty())
    std::copy(local.begin(), local.end(),
              received.bytes.begin() + received.offsets[self_]);

  for (auto& request : requests_)
    request.wait();
  requests_.clear();
  outgoing.clear();
  return received;
} catch (std::bad_alloc const&) {
  // A peer may already be waiting for this rank. Do not return locally.
  amrex::Abort("Insufficient host memory for distributed record exchange.");
  throw;
}

} // namespace lbm3d::preprocess
