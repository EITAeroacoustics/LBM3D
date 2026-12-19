#include "DistributedRecords.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <cstdint>
#include <new>
#include <utility>

namespace lbm3d::preprocess {

ReceivedByteChunks ExchangeByteChunks(RecordBuffers&& outgoing) try {
  int const ranks = amrex::ParallelDescriptor::NProcs();
  int const rank = amrex::ParallelDescriptor::MyProc();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      outgoing.size() == static_cast<std::size_t>(ranks),
      "Distributed transport needs one outgoing buffer per MPI rank.");
  if (ranks == 1) {
    auto const size = outgoing.front().size();
    auto bytes = std::move(outgoing.front());
    outgoing.clear();
    return {std::move(bytes), {0, size}};
  }
  std::vector<std::uint64_t> send_counts(ranks);
  std::vector<std::uint64_t> receive_counts(ranks);
  for (int peer = 0; peer < ranks; ++peer) {
    send_counts[peer] = outgoing[peer].size();
  }
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  BL_MPI_REQUIRE(MPI_Alltoall(send_counts.data(), 1, MPI_UINT64_T,
                              receive_counts.data(), 1, MPI_UINT64_T, comm));
  ReceivedByteChunks received;
  received.offsets.resize(outgoing.size() + 1);
  // No allocation may invalidate the request list or unwind the byte buffers
  // while an MPI operation still owns them.
  constexpr std::size_t chunk_bytes = 16 * 1024 * 1024;
  constexpr int message_tag = 17319;
  std::vector<MPI_Request> requests;
  std::size_t request_count = 0;
  for (int peer = 0; peer < ranks; ++peer) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        receive_counts[peer] <=
            received.bytes.max_size() - received.offsets[peer],
        "Distributed transport receive exceeds host vector capacity.");
    if (peer != rank) {
      for (auto bytes : {send_counts[peer], receive_counts[peer]}) {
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
  received.bytes.resize(received.offsets.back());
  std::copy(outgoing[rank].begin(), outgoing[rank].end(),
            received.bytes.begin() + received.offsets[rank]);

  for (int sender = 0; sender < ranks; ++sender) {
    if (sender == rank) {
      continue;
    }
    for (std::size_t position = 0; position < receive_counts[sender];
         position += chunk_bytes) {
      int const count = static_cast<int>(std::min<std::size_t>(
          chunk_bytes, receive_counts[sender] - position));
      MPI_Request request;
      BL_MPI_REQUIRE(
          MPI_Irecv(received.bytes.data() + received.offsets[sender] + position,
                    count, MPI_BYTE, sender, message_tag, comm, &request));
      requests.push_back(request);
    }
  }
  for (int destination = 0; destination < ranks; ++destination) {
    if (destination == rank) {
      continue;
    }
    for (std::size_t position = 0; position < send_counts[destination];
         position += chunk_bytes) {
      int const count = static_cast<int>(std::min<std::size_t>(
          chunk_bytes, send_counts[destination] - position));
      MPI_Request request;
      BL_MPI_REQUIRE(MPI_Isend(outgoing[destination].data() + position, count,
                               MPI_BYTE, destination, message_tag, comm,
                               &request));
      requests.push_back(request);
    }
  }
  for (MPI_Request& request : requests) {
    BL_MPI_REQUIRE(MPI_Wait(&request, MPI_STATUS_IGNORE));
  }
  outgoing.clear();
  return received;
} catch (std::bad_alloc const&) {
  // A peer may already be waiting for this rank. Do not return locally.
  amrex::Abort("Insufficient host memory for distributed record exchange.");
  throw;
}

} // namespace lbm3d::preprocess
