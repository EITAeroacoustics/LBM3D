#include "BlockArchive.H"

namespace lbm3d::case_io {
std::uint64_t Digest(char const* data, std::size_t size, std::uint64_t seed) {
  for (std::size_t i = 0; i < size; ++i)
    seed = (seed ^ static_cast<unsigned char>(data[i])) * 1099511628211ULL;
  return seed;
}
} // namespace lbm3d::case_io
