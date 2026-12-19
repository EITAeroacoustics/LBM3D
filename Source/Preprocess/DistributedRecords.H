#ifndef LBM3D_PREPROCESS_DISTRIBUTED_RECORDS_H_
#define LBM3D_PREPROCESS_DISTRIBUTED_RECORDS_H_

#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace lbm3d::preprocess {

using RecordBuffers = std::vector<std::vector<char>>;

struct ReceivedByteChunks {
  std::vector<char> bytes;
  std::vector<std::size_t> offsets;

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

// Consume rank-addressed byte streams and release send buffers before the
// caller parses received records. No complete stream is limited by MPI int.
// Transient records remain local to the same executable; the on-disk case
// format is independent of the in-memory record layout.
ReceivedByteChunks ExchangeByteChunks(RecordBuffers&& outgoing);

template <typename Record>
void AppendRecord(std::vector<char>& bytes, Record const& record) {
  static_assert(std::is_trivially_copyable_v<Record>);
  auto const* data = reinterpret_cast<char const*>(&record);
  bytes.insert(bytes.end(), data, data + sizeof(Record));
}

} // namespace lbm3d::preprocess

#endif
