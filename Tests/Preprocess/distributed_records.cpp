#include <DistributedRecords.H>
#include <PeerPayload.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>

#include <mpi.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

// Exercise host-sized messages without allocating the represented payload.
void CheckChunkRanges() {
  using RecordChunks = lbm3d::PeerChunks<char>;
  constexpr std::size_t width = 16 * 1024 * 1024;
  constexpr std::size_t high = std::size_t{1} << 31;
  using DoubleChunks = lbm3d::PeerChunks<double>;
  static_assert(DoubleChunks::Width == width / sizeof(double));
  static_assert(DoubleChunks{high + 1}.Count() ==
                high / DoubleChunks::Width + 1);
  constexpr auto limit = lbm3d::preprocess::MaxRecordBytes;
  static_assert(RecordChunks{limit}.Count() ==
                limit / width + (limit % width != 0));
  for (auto bytes :
       std::array<std::size_t, 10>{0, 1, width - 1, width, width + 1, 2 * width,
                                   high - 1, high, high + 19, 2 * high + 19}) {
    RecordChunks const chunks{bytes};
    std::size_t next = 0, requests = 0;
    chunks.ForEach([&](std::size_t offset, int count) {
      AMREX_ALWAYS_ASSERT(offset == next && count > 0);
      next += static_cast<std::size_t>(count);
      AMREX_ALWAYS_ASSERT(next <= bytes &&
                          (next == bytes || count == int(width)));
      ++requests;
    });
    AMREX_ALWAYS_ASSERT(next == bytes && requests == chunks.Count() &&
                        requests == bytes / width + (bytes % width != 0));
  }
}

// Cross a typed chunk boundary with an empty reverse stream and idle ranks.
void CheckTypedPayload(int rank, int ranks) {
  if (ranks < 2)
    return;
  constexpr auto n = lbm3d::PeerChunks<double>::Width + 3;
  amrex::PODVector<double> source(rank == 0 ? n : 0);
  amrex::PODVector<double> target(rank == ranks - 1 ? n : 0);
  for (std::size_t i = 0; i < source.size(); ++i)
    source[i] = static_cast<double>(i) + 0.5;
  amrex::Vector<amrex::ParallelDescriptor::Message> requests;
  lbm3d::ExchangePeerPayloads(target.data(), requests, [&](auto visit) {
    if (rank == 0 || rank == ranks - 1)
      visit(ranks - 1 - rank, source.data(), source.size(), 0, target.size());
  });
  AMREX_ALWAYS_ASSERT(requests.empty());
  for (std::size_t i = 0; i < target.size(); ++i)
    AMREX_ALWAYS_ASSERT(target[i] == static_cast<double>(i) + 0.5);
}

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

// Send two requests to rank zero from each participating rank. Reuse the
// cleared reply table for an empty round, including on isolated ranks.
void CheckDirectReplies(lbm3d::preprocess::RecordExchangeWorkspace& exchange,
                        int rank, bool participates) {
  using namespace lbm3d::preprocess;
  RecordBuffers requests, replies;
  for (bool active : {true, false}) {
    requests.resize(exchange.Slots());
    int const expected = active && participates ? 2 : 0;
    for (int i = 0; i < expected; ++i)
      AppendRecord(requests[exchange.Slot(0)], rank + i);
    int seen = 0;
    OneToOneReplies<int, std::uint64_t>::Exchange(
        exchange, std::move(requests), replies,
        [&](int value) {
          AMREX_ALWAYS_ASSERT(rank == 0 && active);
          return std::uint64_t{100} + value;
        },
        [&](std::uint64_t value, int sender) {
          AMREX_ALWAYS_ASSERT(sender == 0 &&
                              value == std::uint64_t{100} + rank + seen);
          ++seen;
        });
    AMREX_ALWAYS_ASSERT(seen == expected && requests.empty() &&
                        replies.empty());
  }
}

// Exercise single, paired and known counts on the same workspace. In the
// sparse case at eight ranks, 0 talks to 2 and 7 while others have only self.
// The two streams run in opposite directions with unequal sizes.
void CheckNeighbors(int rank, int ranks, bool all_ranks) {
  using namespace lbm3d::preprocess;
  std::vector<int> peers;
  for (int peer = 0; peer < ranks; ++peer) {
    int const leaf = rank == 0 ? peer : rank;
    if (all_ranks || peer == rank ||
        ((rank == 0 || peer == 0) && (leaf == 2 || leaf == ranks - 1)))
      peers.push_back(peer);
  }
  // Receive one record per sparse slot and decode it after the plan's
  // original owner is gone. A slot need not equal its sender's rank.
  auto const map = all_ranks ? std::vector<int>{} : peers;
  auto const detached = [&] {
    RecordExchangeWorkspace temporary(map);
    RecordBuffers sends(peers.size());
    for (int peer : peers)
      AppendRecord(sends[temporary.Slot(peer)], rank);
    return temporary.Exchange(std::move(sends));
  }();
  std::vector<int> decoded;
  detached.ForEach<int>([&](int value, int sender) {
    AMREX_ALWAYS_ASSERT(value == sender);
    decoded.push_back(sender);
  });
  AMREX_ALWAYS_ASSERT(decoded == peers);

  RecordExchangeWorkspace exchange(map);
  AMREX_ALWAYS_ASSERT(exchange.Slots() == static_cast<int>(peers.size()));
  CheckDirectReplies(exchange, rank, peers.front() == 0);
  RecordBuffers first(peers.size()), second(peers.size());
  for (int peer : peers) {
    if (peer == 0)
      AppendRecord(first[exchange.Slot(peer)], rank);
    if (rank == 0)
      AppendRecord(second[exchange.Slot(peer)], std::uint64_t(100 + peer));
  }
  auto const [a, b] = exchange.PairedReceiveCounts(first, second);
  if (ranks > 1) {
    AMREX_ALWAYS_ASSERT(a.size() == peers.size() && b.size() == peers.size());
    for (std::size_t i = 0; i < peers.size(); ++i) {
      AMREX_ALWAYS_ASSERT(a[i] == (rank == 0 ? sizeof(int) : 0));
      AMREX_ALWAYS_ASSERT(b[i] == (peers[i] == 0 ? sizeof(std::uint64_t) : 0));
    }
  }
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
  using Replies = OneToOneReplies<int, std::uint64_t>;
  Replies delayed(exchange, outgoing);
  RecordCounts counts;
  auto const tagged = exchange.ExchangeAndCollect<int, Tagged>(
      std::move(outgoing), "Incomplete tagged record.",
      [](int value, int sender) { return Tagged{value, sender}; }, &counts);
  // A different exchange overwrites the workspace offsets before reply use.
  outgoing.resize(peers.size());
  exchange.ExchangeAndVisit<int>(std::move(outgoing),
                                 [](int, int) { AMREX_ALWAYS_ASSERT(false); });
  AMREX_ALWAYS_ASSERT(counts.size() == peers.size());
  AMREX_ALWAYS_ASSERT(tagged.size() == (rank == 0 ? peers.size() + 1 : 0));
  Replies::Reserve(outgoing, counts);
  std::size_t cursor = 0;
  for (std::size_t i = 0; i < peers.size(); ++i) {
    auto const expected_count = rank == 0 ? (i == 0 ? 2u : 1u) : 0u;
    AMREX_ALWAYS_ASSERT(counts[i] == expected_count);
    for (int j = 0; j < static_cast<int>(expected_count); ++j) {
      AMREX_ALWAYS_ASSERT(tagged[cursor].sender == peers[i]);
      AMREX_ALWAYS_ASSERT(tagged[cursor].value == 100 + peers[i] + j);
      AppendRecord(outgoing[i], std::uint64_t(tagged[cursor].value));
      ++cursor;
    }
  }
  int seen = 0;
  auto const sizes_used = std::move(delayed).Deliver(
      std::move(outgoing), [&](std::uint64_t value, int sender) {
        AMREX_ALWAYS_ASSERT(sender == 0 &&
                            value == std::uint64_t{100} + rank + seen);
        ++seen;
      });
  AMREX_ALWAYS_ASSERT(seen == (rank == 0 ? 2 : int(peers.front() == 0)));
  AMREX_ALWAYS_ASSERT(sizes_used.size() == peers.size());
  for (std::size_t i = 0; i < peers.size(); ++i)
    AMREX_ALWAYS_ASSERT(sizes_used[i] ==
                        (i == 0 ? seen : 0) * sizeof(std::uint64_t));
}

// Zero-length contributions must not change rank numbering. Use a nonzero
// root as well as the I/O rank, then check tag agreement in CheckNeighbors.
void CheckGather(int rank, int ranks) {
  using namespace lbm3d::preprocess;
  for (int phase = 0; phase < 3; ++phase) {
    int const root = phase == 0 ? 0 : ranks - 1;
    auto length = [&](int peer) {
      if (phase == 2 || (phase == 0 && peer == root))
        return 0;
      return 1 + peer % 2;
    };
    RecordBuffer payload;
    for (int i = 0; i < length(rank); ++i)
      AppendRecord(payload, 2 * rank + i);
    auto const incoming = GatherByteChunks(std::move(payload), root);
    AMREX_ALWAYS_ASSERT(incoming.offsets.size() ==
                        static_cast<std::size_t>(rank == root ? ranks : 2) + 1);
    if (rank != root)
      AMREX_ALWAYS_ASSERT(incoming.bytes.empty());
    std::vector<int> received, expected;
    incoming.ForEach<int>([&](int value, int sender) {
      AMREX_ALWAYS_ASSERT(sender == value / 2);
      received.push_back(value);
    });
    if (rank == root)
      for (int peer = 0; peer < ranks; ++peer)
        for (int i = 0; i < length(peer); ++i)
          expected.push_back(2 * peer + i);
    AMREX_ALWAYS_ASSERT(received == expected);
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

  CheckChunkRanges();
  CheckTypedPayload(rank, ranks);
  CheckGather(rank, ranks);
  CheckNeighbors(rank, ranks, false);
  CheckNeighbors(rank, ranks, true);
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
    CheckDirectReplies(exchange, rank, true);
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
