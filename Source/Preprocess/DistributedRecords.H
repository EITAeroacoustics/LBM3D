#ifndef LBM3D_PREPROCESS_DISTRIBUTED_RECORDS_H_
#define LBM3D_PREPROCESS_DISTRIBUTED_RECORDS_H_

#include <AMReX_BLassert.H>
#include <AMReX_PODVector.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Vector.H>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace lbm3d::preprocess {

// Transient host bytes. Each byte is written by packing, self-copy or
// receive before use. Keep a movable buffer for the single-rank path.
using RecordBuffer = amrex::PODVector<char>;
using RecordBuffers = std::vector<RecordBuffer>;
using RecordCounts = amrex::PODVector<std::uint64_t>;
using RecordOffsets = amrex::PODVector<std::size_t>;
inline constexpr std::size_t MaxRecordBytes =
    std::numeric_limits<std::ptrdiff_t>::max();

struct ReceivedByteChunks {
  RecordBuffer bytes;
  RecordOffsets offsets;
  // Sparse offsets index slots. ForEach translates them to MPI ranks.
  std::shared_ptr<std::vector<int> const> senders = {};

  // A record may span MPI chunks, never two senders. Replies on the same
  // plan can use the sender slot and its validated record count directly.
  template <class Record, class Visit>
  void ForEachWithSlot(Visit visit,
                       char const* incomplete =
                           "Incomplete distributed transport record.") const {
    static_assert(std::is_trivially_copyable_v<Record>);
    for (std::size_t sender = 0; sender + 1 < offsets.size(); ++sender) {
      auto const end = offsets[sender + 1];
      auto const length = end - offsets[sender];
      if (length % sizeof(Record) != 0)
        throw std::runtime_error(incomplete);
      for (auto cursor = offsets[sender]; cursor < end;
           cursor += sizeof(Record)) {
        Record record;
        std::memcpy(&record, bytes.data() + cursor, sizeof(Record));
        visit(record, sender, length / sizeof(Record));
      }
    }
  }

  template <class Record, class Visit>
  void ForEach(Visit visit,
               char const* incomplete =
                   "Incomplete distributed transport record.") const {
    ForEachWithSlot<Record>(
        [&](Record& record, std::size_t slot, std::size_t) {
          visit(record, senders ? (*senders)[slot] : static_cast<int>(slot));
        },
        incomplete);
  }
};

// The default addresses all ranks. Sparse peers must be symmetric, sorted
// and unique, including self even on an empty rank. All ranks must agree on
// the mode and sequence of exchanges so AMReX tags advance in lockstep.
class RecordExchangeWorkspace {
public:
  explicit RecordExchangeWorkspace(std::vector<int> peers = {});
  int Slots() const { return slots_; }
  int Slot(int peer);

  // Discover both byte counts together, then consume each payload separately.
  std::pair<RecordCounts, RecordCounts>
  PairedReceiveCounts(RecordBuffers const& first, RecordBuffers const& second);

  ReceivedByteChunks Exchange(RecordBuffers&& outgoing,
                              RecordCounts const& known = {});

  // The callback borrows the payload synchronously. Keep only the offset
  // storage for the next exchange, even if its record type is different.
  template <typename Consume>
  void ExchangeAndConsume(RecordBuffers&& outgoing, Consume consume,
                          RecordCounts const& known = {}) {
    auto incoming = Exchange(std::move(outgoing), known);
    consume(std::as_const(incoming));
    offsets_ = std::move(incoming.offsets);
  }

  template <typename Record, typename Visit>
  void ExchangeAndVisit(RecordBuffers&& outgoing, Visit visit,
                        RecordCounts const& known = {}) {
    ExchangeAndConsume(
        std::move(outgoing),
        [&](ReceivedByteChunks const& incoming) {
          incoming.ForEach<Record>(visit);
        },
        known);
  }

  // Sorting requires aligned, mutable records in sender order. Validate
  // each sender separately, even if the concatenated byte count is valid.
  // Project each record and its MPI sender directly into the final storage.
  // Optional record counts are indexed by sender slot. Own them separately
  // so they survive workspace reuse, including exchanges of other types.
  template <class Record, class Result = Record, class Project>
  amrex::PODVector<Result>
  ExchangeAndCollect(RecordBuffers&& outgoing, char const* incomplete,
                     Project project, RecordCounts* counts = nullptr) {
    amrex::PODVector<Result> records;
    ExchangeAndConsume(
        std::move(outgoing), [&](ReceivedByteChunks const& incoming) {
          auto const count = incoming.bytes.size() / sizeof(Record);
          if (count > MaxRecordBytes / sizeof(Result))
            throw std::length_error(
                "Distributed records exceed host capacity.");
          records.resize(count, amrex::GrowthStrategy::Exact);
          auto next = records.begin();
          incoming.ForEach<Record>(
              [&](Record const& record, int sender) {
                *next++ = project(record, sender);
              },
              incomplete);
          if (counts) {
            auto const& offsets = incoming.offsets;
            counts->resize(offsets.size() - 1, amrex::GrowthStrategy::Exact);
            for (std::size_t i = 0; i < counts->size(); ++i)
              (*counts)[i] = (offsets[i + 1] - offsets[i]) / sizeof(Record);
          }
        });
    return records;
  }

private:
  void DiscoverCounts(RecordBuffers const& first,
                      RecordBuffers const* second = nullptr);
  int Rank(int slot) const { return peers_ ? (*peers_)[slot] : slot; }
  // Received data can outlive the workspace without copying the peer list.
  std::shared_ptr<std::vector<int> const> peers_;
  int slots_, self_, last_ = 0;
  RecordCounts send_, receive_;
  RecordOffsets offsets_;
  // Retain capacity only. Every message is complete before Exchange returns.
  amrex::Vector<amrex::ParallelDescriptor::Message> requests_;
};

// Consume rank-addressed byte streams and release send buffers before the
// caller parses received records. No complete stream is limited by MPI int.
// Transient records remain local to the same executable; the on-disk case
// format is independent of the in-memory record layout.
// If the protocol fixes incoming sizes, all ranks must supply one byte count
// per sender (including zeroes). Otherwise all ranks discover them together.
inline ReceivedByteChunks ExchangeByteChunks(RecordBuffers&& outgoing,
                                             RecordCounts receive_counts = {}) {
  return RecordExchangeWorkspace{}.Exchange(std::move(outgoing),
                                            receive_counts);
}

// Save the reverse counts before Exchange consumes the requests. Only
// valid when each request gets one reply from the same peer. Keep zero
// slots, including on idle ranks, so no rank enters count discovery.
template <typename Request, typename Reply>
RecordCounts OneToOneReplyBytes(RecordBuffers const& requests) {
  static_assert(std::is_trivially_copyable_v<Request> &&
                std::is_trivially_copyable_v<Reply>);
  RecordCounts sizes(requests.size());
  for (std::size_t slot = 0; slot < requests.size(); ++slot) {
    auto const bytes = requests[slot].size();
    AMREX_ALWAYS_ASSERT(bytes % sizeof(Request) == 0);
    auto const count = bytes / sizeof(Request);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        count <= MaxRecordBytes / sizeof(Reply),
        "Distributed replies exceed host capacity.");
    sizes[slot] = count * sizeof(Reply);
  }
  return sizes;
}

template <typename Record>
void ReserveRecords(RecordBuffer& bytes, std::size_t count) {
  static_assert(std::is_trivially_copyable_v<Record>);
  if (count > MaxRecordBytes / sizeof(Record))
    throw std::length_error("Distributed record buffer exceeds host capacity.");
  bytes.reserve(count * sizeof(Record), amrex::GrowthStrategy::Exact);
}

template <typename Record>
void AppendRecord(RecordBuffer& bytes, Record const& record) {
  static_assert(std::is_trivially_copyable_v<Record>);
  if (bytes.size() > MaxRecordBytes - sizeof(Record))
    throw std::length_error("Distributed record buffer exceeds host capacity.");
  auto const* data = reinterpret_cast<char const*>(&record);
  bytes.insert(bytes.end(), data, data + sizeof(Record));
}

} // namespace lbm3d::preprocess

#endif
