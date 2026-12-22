#include "DistributedRecords.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <cstdint>
#include <new>
#include <utility>

namespace lbm3d::preprocess {
namespace {
// Facet hashes may target any rank, including an otherwise empty one.
void DiscoverCounts(RecordBuffers const& first, RecordCounts& send,
                    RecordCounts& received,
                    RecordBuffers const* second = nullptr) {
  int const width = second ? 2 : 1;
  send.resize(first.size() * width, amrex::GrowthStrategy::Exact);
  for (std::size_t peer = 0; peer < first.size(); ++peer) {
    send[width * peer] = first[peer].size();
    if (second)
      send[width * peer + 1] = (*second)[peer].size();
  }
  received.resize(send.size(), amrex::GrowthStrategy::Exact);
  BL_MPI_REQUIRE(MPI_Alltoall(send.data(), width, MPI_UINT64_T, received.data(),
                              width, MPI_UINT64_T,
                              amrex::ParallelDescriptor::Communicator()));
}
} // namespace

std::pair<RecordCounts, RecordCounts>
PairedReceiveCounts(RecordBuffers const& first,
                    RecordBuffers const& second) try {
  auto const ranks =
      static_cast<std::size_t>(amrex::ParallelDescriptor::NProcs());
  AMREX_ALWAYS_ASSERT(first.size() == ranks && second.size() == ranks);
  if (ranks == 1)
    return {};
  RecordCounts send, received;
  DiscoverCounts(first, send, received, &second);
  RecordCounts a(ranks), b(ranks);
  for (std::size_t peer = 0; peer < ranks; ++peer) {
    a[peer] = received[2 * peer];
    b[peer] = received[2 * peer + 1];
  }
  return {std::move(a), std::move(b)};
} catch (std::bad_alloc const&) {
  amrex::Abort("Insufficient host memory for distributed record counts.");
  throw;
}

ReceivedByteChunks
RecordExchangeWorkspace::Exchange(RecordBuffers&& outgoing,
                                  RecordCounts const& known) try {
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const rank = amrex::ParallelDescriptor::MyProc();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      outgoing.size() == static_cast<std::size_t>(ranks),
      "Distributed transport needs one outgoing buffer per MPI rank.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      known.empty() || (known.size() == outgoing.size() &&
                        known[rank] == outgoing[rank].size()),
      "Invalid distributed transport receive counts.");
  ReceivedByteChunks received{{}, std::move(offsets_)};
  received.offsets.resize(outgoing.size() + 1, amrex::GrowthStrategy::Exact);
  received.offsets[0] = 0;
  if (ranks == 1) {
    received.offsets[1] = outgoing.front().size();
    received.bytes = std::move(outgoing.front());
    outgoing.clear();
    return received;
  }
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  if (known.empty())
    DiscoverCounts(outgoing, send_, receive_);
  auto const& receive_counts = known.empty() ? receive_ : known;
  // No allocation may invalidate the request list or unwind the byte buffers
  // while an MPI operation still owns them.
  constexpr std::size_t chunk_bytes = 16 * 1024 * 1024;
  namespace pd = amrex::ParallelDescriptor;
  int const message_tag = pd::SeqNum();
  std::vector<pd::Message> requests;
  std::size_t request_count = 0;
  for (int peer = 0; peer < ranks; ++peer) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        receive_counts[peer] <= MaxRecordBytes - received.offsets[peer],
        "Distributed transport receive exceeds host vector capacity.");
    if (peer != rank) {
      std::uint64_t const sent = outgoing[peer].size();
      for (auto bytes : {sent, receive_counts[peer]}) {
        auto const chunks = bytes / chunk_bytes + (bytes % chunk_bytes != 0);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            chunks <= requests.max_size() - request_count,
            "Distributed transport exceeds MPI request storage capacity.");
        request_count += chunks;
      }
    }
    received.offsets[peer + 1] =
        received.offsets[peer] + static_cast<std::size_t>(receive_counts[peer]);
  }
  requests.reserve(request_count);
  received.bytes.resize(received.offsets.back(), amrex::GrowthStrategy::Exact);
  for (int sender = 0; sender < ranks; ++sender) {
    if (sender == rank) {
      continue;
    }
    for (std::size_t position = 0; position < receive_counts[sender];
         position += chunk_bytes) {
      int const count = static_cast<int>(std::min<std::size_t>(
          chunk_bytes, receive_counts[sender] - position));
      requests.push_back(
          pd::Arecv(received.bytes.data() + received.offsets[sender] + position,
                    count, sender, message_tag, comm));
    }
  }
  for (int destination = 0; destination < ranks; ++destination) {
    if (destination == rank) {
      continue;
    }
    auto const size = outgoing[destination].size();
    for (std::size_t position = 0; position < size; position += chunk_bytes) {
      int const count =
          static_cast<int>(std::min<std::size_t>(chunk_bytes, size - position));
      requests.push_back(pd::Asend(outgoing[destination].data() + position,
                                   count, destination, message_tag, comm));
    }
  }
  // The self interval is disjoint from every posted receive.
  if (!outgoing[rank].empty())
    std::copy(outgoing[rank].begin(), outgoing[rank].end(),
              received.bytes.begin() + received.offsets[rank]);

  for (auto& request : requests)
    request.wait();
  outgoing.clear();
  return received;
} catch (std::bad_alloc const&) {
  // A peer may already be waiting for this rank. Do not return locally.
  amrex::Abort("Insufficient host memory for distributed record exchange.");
  throw;
}

} // namespace lbm3d::preprocess
