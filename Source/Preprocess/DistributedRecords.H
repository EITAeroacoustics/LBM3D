#ifndef LBM3D_PREPROCESS_DISTRIBUTED_RECORDS_H_
#define LBM3D_PREPROCESS_DISTRIBUTED_RECORDS_H_

#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace lbm3d::preprocess {

struct ReceivedByteChunks {
  std::vector<char> bytes;
  std::vector<std::size_t> offsets;
};

// Consume rank-addressed byte streams and release send buffers before the
// caller parses received records. No complete stream is limited by MPI int.
// Transient records remain local to the same executable; the on-disk case
// format uses portable decimal text.
ReceivedByteChunks
ExchangeByteChunks(std::vector<std::vector<char>>&& outgoing);

template <typename Record>
void AppendRecord(std::vector<char>& bytes, Record const& record) {
  static_assert(std::is_trivially_copyable_v<Record>);
  auto const* data = reinterpret_cast<char const*>(&record);
  bytes.insert(bytes.end(), data, data + sizeof(Record));
}

template <typename Record>
Record ReadRecord(std::vector<char> const& bytes, std::size_t& cursor,
                  std::size_t end) {
  static_assert(std::is_trivially_copyable_v<Record>);
  if (cursor > end || end - cursor < sizeof(Record)) {
    throw std::runtime_error("Incomplete distributed transport record.");
  }
  Record record;
  std::memcpy(&record, bytes.data() + cursor, sizeof(Record));
  cursor += sizeof(Record);
  return record;
}

} // namespace lbm3d::preprocess

#endif
