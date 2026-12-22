#include <DistributedRecords.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace {

std::size_t PayloadBytes(int source, int destination, int phase, int ranks) {
  if (source == destination) {
    return 7;
  }
  // Keep all peer pairs and empty streams. One multi-chunk message per
  // rank is sufficient to exercise the 16 MiB boundary and the short tail.
  if ((source + destination + phase) % 2 != 0)
    return 0;
  return destination == (source + 1) % ranks ? 16 * 1024 * 1024 + 19 : 19;
}

} // namespace

int main(int argc, char* argv[]) {
  if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
    return 1;
  }
  amrex::Initialize(argc, argv);
  int const rank = amrex::ParallelDescriptor::MyProc();
  int const ranks = amrex::ParallelDescriptor::NProcs();

  // The concatenated length is valid, but neither sender has a full record.
  lbm3d::preprocess::ReceivedByteChunks const split{{1, 2, 3, 4}, {0, 1, 4}};
  bool rejected = false;
  try {
    split.ForEach<std::uint32_t>([](auto, int) { AMREX_ALWAYS_ASSERT(false); });
  } catch (std::runtime_error const&) {
    rejected = true;
  }
  AMREX_ALWAYS_ASSERT(rejected);

  // Reverse a single edge across an empty round. Reused metadata must
  // describe the current round even on ranks with neither sends nor receives.
  {
    lbm3d::preprocess::RecordExchangeWorkspace exchange;
    lbm3d::preprocess::RecordBuffers sparse;
    for (int phase = 0; phase < 3; ++phase) {
      sparse.resize(ranks);
      int const source = phase == 0 ? 0 : ranks - 1;
      int const destination = phase == 0 ? ranks - 1 : 0;
      std::uint64_t const value = 73 + phase;
      if (phase != 1 && rank == source)
        lbm3d::preprocess::AppendRecord(sparse[destination], value);
      int visits = 0;
      exchange.ExchangeAndVisit<std::uint64_t>(
          std::move(sparse), [&](auto received, int sender) {
            AMREX_ALWAYS_ASSERT(sender == source && received == value);
            ++visits;
          });
      AMREX_ALWAYS_ASSERT(sparse.empty());
      AMREX_ALWAYS_ASSERT(visits == (phase != 1 && rank == destination));
    }
  }

  for (int phase = 0; phase < 2; ++phase) {
    lbm3d::preprocess::RecordBuffers outgoing(ranks);
    for (int destination = 0; destination < ranks; ++destination) {
      std::size_t const length = PayloadBytes(rank, destination, phase, ranks);
      outgoing[destination].resize(length);
      for (std::size_t index = 0; index < length; ++index) {
        outgoing[destination][index] = static_cast<char>(
            (rank * 37 + destination * 11 + phase + index) % 251);
      }
    }
    auto const* self = outgoing[rank].data();
    auto const received =
        lbm3d::preprocess::ExchangeByteChunks(std::move(outgoing));
    AMREX_ALWAYS_ASSERT(outgoing.empty());
    if (ranks == 1)
      AMREX_ALWAYS_ASSERT(received.bytes.data() == self);
    AMREX_ALWAYS_ASSERT(received.offsets.size() ==
                        static_cast<std::size_t>(ranks + 1));
    for (int sender = 0; sender < ranks; ++sender) {
      std::size_t const length = PayloadBytes(sender, rank, phase, ranks);
      AMREX_ALWAYS_ASSERT(
          received.offsets[sender + 1] - received.offsets[sender] == length);
      for (std::size_t index = 0; index < length; ++index) {
        char const expected =
            static_cast<char>((sender * 37 + rank * 11 + phase + index) % 251);
        AMREX_ALWAYS_ASSERT(received.bytes[received.offsets[sender] + index] ==
                            expected);
      }
    }
  }

  amrex::Finalize();
  return MPI_Finalize() == MPI_SUCCESS ? 0 : 1;
}
