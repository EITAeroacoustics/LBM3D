#include <DistributedRecords.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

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

// At eight ranks 0 talks to 2 and 7, while all other ranks have only a
// self slot. The two streams run in opposite directions with unequal sizes.
void CheckNeighbors(int rank, int ranks) {
  using namespace lbm3d::preprocess;
  std::vector<int> peers;
  for (int peer = 0; peer < ranks; ++peer) {
    int const leaf = rank == 0 ? peer : rank;
    if (peer == rank ||
        ((rank == 0 || peer == 0) && (leaf == 2 || leaf == ranks - 1)))
      peers.push_back(peer);
  }
  RecordExchangeWorkspace exchange(peers);
  AMREX_ALWAYS_ASSERT(exchange.Slots() == static_cast<int>(peers.size()));
  RecordBuffers first(peers.size()), second(peers.size());
  for (int peer : peers) {
    if (peer == 0)
      AppendRecord(first[exchange.Slot(peer)], rank);
    if (rank == 0)
      AppendRecord(second[exchange.Slot(peer)], std::uint64_t(100 + peer));
  }
  auto const [a, b] = exchange.PairedReceiveCounts(first, second);
  // The reverse stream has one wider record per request, even for self.
  auto const expected = OneToOneReplyBytes<int, std::uint64_t>(first);
  if (ranks == 1) {
    AMREX_ALWAYS_ASSERT(b.empty());
    AMREX_ALWAYS_ASSERT(expected.size() == 1 &&
                        expected[0] == sizeof(std::uint64_t));
  } else {
    AMREX_ALWAYS_ASSERT(expected.size() == b.size());
    for (std::size_t i = 0; i < b.size(); ++i)
      AMREX_ALWAYS_ASSERT(expected[i] == b[i]);
  }
  std::vector<int> sources;
  RecordBuffers replies(peers.size());
  exchange.ExchangeAndVisit<int>(
      std::move(first),
      [&](int value, int sender) {
        AMREX_ALWAYS_ASSERT(rank == 0 && sender == value);
        sources.push_back(sender);
        AppendRecord(replies[exchange.Slot(sender)], value);
      },
      a);
  if (rank == 0)
    AMREX_ALWAYS_ASSERT(sources == peers);
  int visits = 0;
  exchange.ExchangeAndVisit<std::uint64_t>(
      std::move(second),
      [&](auto value, int sender) {
        AMREX_ALWAYS_ASSERT(sender == 0 && value == std::uint64_t(100 + rank));
        ++visits;
      },
      b);
  AMREX_ALWAYS_ASSERT(visits == (peers.front() == 0));
  auto const empty = exchange.Exchange(RecordBuffers(peers.size()));
  AMREX_ALWAYS_ASSERT(empty.bytes.empty() &&
                      empty.offsets.size() == peers.size() + 1);
  RecordCounts sizes(peers.size());
  for (int peer : peers)
    sizes[exchange.Slot(peer)] = peer == 0 ? sizeof(int) : 0;
  exchange.ExchangeAndVisit<int>(
      std::move(replies),
      [&](int value, int sender) {
        AMREX_ALWAYS_ASSERT(sender == 0 && value == rank);
        --visits;
      },
      sizes);
  AMREX_ALWAYS_ASSERT(visits == 0);

  // Collect in sender order, including self on rank zero. At four ranks,
  // slots 0, 1, 2 identify senders 0, 2, 3. All other ranks receive nothing.
  struct Tagged {
    int value;
    int sender;
  };
  RecordBuffers outgoing(peers.size());
  if (peers.front() == 0)
    AppendRecord(outgoing[exchange.Slot(0)], 100 + rank);
  if (rank == 0)
    AppendRecord(outgoing[exchange.Slot(0)], 101);
  RecordCounts counts;
  auto const tagged = exchange.ExchangeAndCollect<int, Tagged>(
      std::move(outgoing), "Incomplete tagged record.",
      [](int value, int sender) { return Tagged{value, sender}; }, &counts);
  // A different exchange overwrites the workspace offsets before reply use.
  exchange.ExchangeAndVisit<int>(RecordBuffers(peers.size()),
                                 [](int, int) { AMREX_ALWAYS_ASSERT(false); });
  AMREX_ALWAYS_ASSERT(counts.size() == peers.size());
  AMREX_ALWAYS_ASSERT(tagged.size() == (rank == 0 ? peers.size() + 1 : 0));
  std::size_t cursor = 0;
  for (std::size_t i = 0; i < peers.size(); ++i) {
    auto const expected_count = rank == 0 ? (i == 0 ? 2u : 1u) : 0u;
    AMREX_ALWAYS_ASSERT(counts[i] == expected_count);
    for (int j = 0; j < static_cast<int>(expected_count); ++j) {
      AMREX_ALWAYS_ASSERT(tagged[cursor].sender == peers[i]);
      AMREX_ALWAYS_ASSERT(tagged[cursor].value == 100 + peers[i] + j);
      ++cursor;
    }
  }
}

// The last rank sends to itself and rank zero, but receives only from
// itself. Repeat with known counts, then an oversized self allocation.
void CheckSelfTransfer(int rank, int ranks) {
  using namespace lbm3d::preprocess;
  RecordExchangeWorkspace exchange;
  for (int phase = 0; phase < 3; ++phase) {
    RecordBuffers outgoing(ranks);
    ReserveRecords<int>(outgoing[rank], phase == 2 ? 2 : 1);
    AppendRecord(outgoing[rank], rank);
    auto const* local = outgoing[rank].data();
    if (rank == ranks - 1)
      AppendRecord(outgoing[0], rank);
    RecordCounts known;
    if (phase != 0) {
      known.resize(ranks, 0, amrex::GrowthStrategy::Exact);
      known[rank] = sizeof(int);
      if (rank == 0)
        known[ranks - 1] = sizeof(int);
    }
    auto const received = exchange.Exchange(std::move(outgoing), known);
    AMREX_ALWAYS_ASSERT(outgoing.empty());
    if (rank != 0 && phase != 2)
      AMREX_ALWAYS_ASSERT(received.bytes.data() == local);
    AMREX_ALWAYS_ASSERT(received.bytes.capacity() == received.bytes.size());
    int visits = 0;
    received.ForEach<int>([&](int value, int sender) {
      AMREX_ALWAYS_ASSERT(sender == (visits ? ranks - 1 : rank));
      AMREX_ALWAYS_ASSERT(value == sender);
      ++visits;
    });
    AMREX_ALWAYS_ASSERT(visits == (rank == 0 ? 2 : 1));
  }
}

} // namespace

int main(int argc, char* argv[]) {
  if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
    return 1;
  }
  amrex::Initialize(argc, argv);
  int const rank = amrex::ParallelDescriptor::MyProc();
  int const ranks = amrex::ParallelDescriptor::NProcs();

  CheckNeighbors(rank, ranks);
  if (ranks > 1)
    CheckSelfTransfer(rank, ranks);

  // Empty slots must not renumber the following nonempty segments.
  lbm3d::preprocess::ReceivedByteChunks const grouped{{1, 2, 3, 4, 5},
                                                      {0, 0, 2, 2, 5}};
  int seen = 0;
  grouped.ForEachWithSlot<char>(
      [&](char value, std::size_t slot, std::size_t count) {
        ++seen;
        AMREX_ALWAYS_ASSERT(value == seen && slot == (value <= 2 ? 1u : 3u) &&
                            count == (value <= 2 ? 2u : 3u));
      });
  AMREX_ALWAYS_ASSERT(seen == 5);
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
