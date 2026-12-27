#ifndef LBM3D_ARCHIVE_IO_H_
#define LBM3D_ARCHIVE_IO_H_
#include <algorithm>
#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace lbm3d::archive_io {
// The user block distinguishes the archive before H5Fopen. The identity
// attribute in the file must also match before any payload is consumed.
constexpr std::size_t user_block = 512;
inline bool Ready(std::filesystem::path const& path) {
  constexpr std::array<unsigned char, 8> signature{137, 'H', 'D', 'F',
                                                   13,  10,  26,  10};
  struct stat st{};
  if (::lstat(path.c_str(), &st) || !S_ISREG(st.st_mode))
    return false;
  std::array<unsigned char, user_block + 8> header{};
  std::ifstream input(path, std::ios::binary);
  return input.read(reinterpret_cast<char*>(header.data()), header.size()) &&
         !std::equal(signature.begin(), signature.end(), header.begin()) &&
         std::equal(signature.begin(), signature.end(),
                    header.begin() + user_block);
}

inline bool Persist(std::filesystem::path const& path, int rank) {
  if (rank != 0)
    return true;
  int fd = ::open(path.c_str(), O_RDWR | O_NOFOLLOW);
  if (fd < 0)
    return false;
  bool ok = ::fsync(fd) == 0;
  return ::close(fd) == 0 && ok;
}
} // namespace lbm3d::archive_io
#endif
