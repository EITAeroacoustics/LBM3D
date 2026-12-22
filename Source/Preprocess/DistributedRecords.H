#ifndef LBM3D_PREPROCESS_DISTRIBUTED_RECORDS_H_
#define LBM3D_PREPROCESS_DISTRIBUTED_RECORDS_H_

#include <AMReX_PODVector.H>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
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

  // A record may span MPI chunks, never two senders. Copy into a properly
  // aligned object and preserve sender order even for empty ranks.
  template <class Record, class Visit>
  void ForEach(Visit visit,
               char const* incomplete =
                   "Incomplete distributed transport record.") const {
    static_assert(std::is_trivially_copyable_v<Record>);
    for (std::size_t sender = 0; sender + 1 < offsets.size(); ++sender) {
      auto const end = offsets[sender + 1];
      if ((end - offsets[sender]) % sizeof(Record) != 0)
        throw std::runtime_error(incomplete);
      for (auto cursor = offsets[sender]; cursor < end;
           cursor += sizeof(Record)) {
        Record record;
        std::memcpy(&record, bytes.data() + cursor, sizeof(Record));
        visit(record, static_cast<int>(sender));
      }
    }
  }
};

// Discover both byte counts in one collective. The payloads can still be
// exchanged and consumed separately. Single-rank exchanges need no counts.
std::pair<RecordCounts, RecordCounts>
PairedReceiveCounts(RecordBuffers const& first, RecordBuffers const& second);

// Each round rediscovers counts. Only rank-sized metadata survives a visit.
class RecordExchangeWorkspace {
public:
  ReceivedByteChunks Exchange(RecordBuffers&& outgoing,
                              RecordCounts const& known = {});

  template <typename Record, typename Visit>
  void ExchangeAndVisit(RecordBuffers&& outgoing, Visit visit) {
    auto incoming = Exchange(std::move(outgoing));
    incoming.ForEach<Record>(visit);
    offsets_ = std::move(incoming.offsets);
  }

private:
  RecordCounts send_, receive_;
  RecordOffsets offsets_;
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
