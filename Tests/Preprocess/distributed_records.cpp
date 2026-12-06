#include <DistributedRecords.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <cstddef>
#include <utility>
#include <vector>

namespace {

std::size_t PayloadBytes(int source, int destination, int phase) {
  if (source == destination) {
    return 7;
  }
  return (source + destination + phase) % 2 == 0 ? 16 * 1024 * 1024 + 19 : 0;
}

} // namespace

int main(int argc, char* argv[]) {
  if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
    return 1;
  }
  amrex::Initialize(argc, argv);
  int const rank = amrex::ParallelDescriptor::MyProc();
  int const ranks = amrex::ParallelDescriptor::NProcs();

  for (int phase = 0; phase < 2; ++phase) {
    std::vector<std::vector<char>> outgoing(ranks);
    for (int destination = 0; destination < ranks; ++destination) {
      std::size_t const length = PayloadBytes(rank, destination, phase);
      outgoing[destination].resize(length);
      for (std::size_t index = 0; index < length; ++index) {
        outgoing[destination][index] = static_cast<char>(
            (rank * 37 + destination * 11 + phase + index) % 251);
      }
    }
    auto const received =
        lbm3d::preprocess::ExchangeByteChunks(std::move(outgoing));
    AMREX_ALWAYS_ASSERT(received.offsets.size() ==
                        static_cast<std::size_t>(ranks + 1));
    for (int sender = 0; sender < ranks; ++sender) {
      std::size_t const length = PayloadBytes(sender, rank, phase);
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
