#ifndef LBM3D_TEST_ARCHIVE_DIGEST_H_
#define LBM3D_TEST_ARCHIVE_DIGEST_H_
#include <cstddef>
#include <cstdint>

namespace lbm3d::test {
// Independent reference for package records and checkpoint indexes.
inline std::uint64_t
ArchiveDigest(void const* bytes, std::size_t size,
              std::uint64_t value = 14695981039346656037ULL) {
  auto const* data = static_cast<unsigned char const*>(bytes);
  for (std::size_t index = 0; index < size; ++index)
    value = (value ^ data[index]) * 1099511628211ULL;
  return value;
}
} // namespace lbm3d::test
#endif
