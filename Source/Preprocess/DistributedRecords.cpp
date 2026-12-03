#include "DistributedRecords.H"

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <algorithm>
#include <limits>

namespace lbm3d::preprocess {

ReceivedByteChunks
ExchangeByteChunks(std::vector<std::vector<char>> const& outgoing) {
  int const ranks = amrex::ParallelDescriptor::NProcs();
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      outgoing.size() == static_cast<std::size_t>(ranks),
      "Distributed transport needs one outgoing buffer per MPI rank.");
  std::vector<int> send_counts(ranks);
  std::vector<int> send_offsets(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        outgoing[rank].size() <=
            static_cast<std::size_t>(std::numeric_limits<int>::max() -
                                     send_offsets[rank]),
        "Distributed transport byte exchange exceeds MPI int count range.");
    send_counts[rank] = static_cast<int>(outgoing[rank].size());
    send_offsets[rank + 1] = send_offsets[rank] + send_counts[rank];
  }
  std::vector<int> receive_counts(ranks);
  MPI_Comm const comm = amrex::ParallelDescriptor::Communicator();
  MPI_Alltoall(send_counts.data(), 1, MPI_INT, receive_counts.data(), 1,
               MPI_INT, comm);
  ReceivedByteChunks received;
  received.offsets.resize(ranks + 1);
  for (int rank = 0; rank < ranks; ++rank) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        receive_counts[rank] >= 0 &&
            receive_counts[rank] <=
                std::numeric_limits<int>::max() - received.offsets[rank],
        "Distributed transport receive exceeds MPI int count range.");
    received.offsets[rank + 1] = received.offsets[rank] + receive_counts[rank];
  }
  std::vector<char> send_bytes(send_offsets.back());
  for (int rank = 0; rank < ranks; ++rank) {
    std::copy(outgoing[rank].begin(), outgoing[rank].end(),
              send_bytes.begin() + send_offsets[rank]);
  }
  received.bytes.resize(received.offsets.back());
  char empty = 0;
  MPI_Alltoallv(send_bytes.empty() ? &empty : send_bytes.data(),
                send_counts.data(), send_offsets.data(), MPI_CHAR,
                received.bytes.empty() ? &empty : received.bytes.data(),
                receive_counts.data(), received.offsets.data(), MPI_CHAR, comm);
  return received;
}

} // namespace lbm3d::preprocess
