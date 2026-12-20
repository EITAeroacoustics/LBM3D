#ifndef LBM3D_SUBFILES_H_
#define LBM3D_SUBFILES_H_
#include <filesystem>
#include <sstream>
#include <fstream>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/resource.h>
#include <cstdint>
#include <algorithm>

namespace lbm3d::subfiling {
// The native VFD names sidecars by stub inode. Only accept colocated files.
struct Files {
  std::uint64_t stripe = 0;
  std::filesystem::path config;
  std::vector<std::filesystem::path> shards;

  bool Load(std::filesystem::path const& path, int rank = 0, int ranks = 1) {
    struct stat st{};
    if (::lstat(path.c_str(), &st) || !S_ISREG(st.st_mode))
      return false;
    auto base =
        path.filename().string() + ".subfile_" + std::to_string(st.st_ino);
    config = path.parent_path() / (base + ".config");
    if (::lstat(config.c_str(), &st) || !S_ISREG(st.st_mode))
      return false;
    std::ifstream input(config);
    std::string line;
    std::size_t count = 0;
    stripe = 0;
    shards.clear();
    while (std::getline(input, line)) {
      if (line.rfind("stripe_size=", 0) == 0) {
        std::istringstream value(line.substr(12));
        if (stripe || !(value >> stripe) || !stripe || !value.eof())
          return false;
      } else if (line.rfind("subfile_count=", 0) == 0) {
        std::istringstream value(line.substr(14));
        if (count || !(value >> count) || !count || !value.eof())
          return false;
      } else if (line.rfind(base + "_", 0) == 0) {
        auto index = std::to_string(shards.size() + 1);
        auto total = std::to_string(count);
        if (shards.size() >= count ||
            line != base + "_" + std::string(total.size() - index.size(), '0') +
                        index + "_of_" + total)
          return false;
        auto shard = path.parent_path() / line;
        if (shards.size() % ranks == static_cast<std::size_t>(rank) &&
            (::lstat(shard.c_str(), &st) || !S_ISREG(st.st_mode)))
          return false;
        shards.push_back(shard);
      }
    }
    return input.eof() && stripe && count && count == shards.size();
  }

  // An IOC can leave its peers waiting on EFBIG. Reject impossible writes
  // before issuing payload requests. Metadata can still require more space.
  static bool FitsLimit(std::filesystem::path const& path,
                        std::uint64_t bytes) {
    struct rlimit limit{};
    if (::getrlimit(RLIMIT_FSIZE, &limit))
      return false;
    if (limit.rlim_cur == RLIM_INFINITY || bytes <= limit.rlim_cur)
      return true;
    Files files;
    if (!files.Load(path))
      return false;
    auto width = files.stripe;
    auto n = files.shards.size();
    auto rounds = bytes / width / n;
    auto tail = bytes - rounds * width * n;
    return rounds * width + std::min(width, tail) <= limit.rlim_cur;
  }

  static bool Sync(std::filesystem::path const& path) {
    int fd = ::open(path.c_str(), O_RDWR | O_NOFOLLOW);
    if (fd < 0)
      return false;
    bool ok = ::fsync(fd) == 0;
    return ::close(fd) == 0 && ok;
  }

  bool Persist(std::filesystem::path const& path, int rank, int ranks,
               int held = -1) {
    if (!Load(path, rank, ranks))
      return false;
    // HDF5 is closed. Give the config and stub to the first rank
    // without a shard, if any. The caller agrees on all errors before
    // publication, so the three file types need no mutual ordering.
    int metadata = shards.size() < static_cast<std::size_t>(ranks)
                       ? static_cast<int>(shards.size())
                       : 0;
    if (rank == metadata && (!Sync(config) || !Sync(path)))
      return false;
    // A descriptor held since before the writes also reports delayed I/O
    // errors. Never authorize a path that no longer names that file.
    if (held >= 0) {
      struct stat a{}, b{};
      if (std::size_t(rank) >= shards.size() || ::fstat(held, &a) ||
          ::lstat(shards[rank].c_str(), &b) || a.st_dev != b.st_dev ||
          a.st_ino != b.st_ino || ::fsync(held))
        return false;
    }
    for (std::size_t i = rank; i < shards.size(); i += ranks)
      if ((held < 0 || i != std::size_t(rank)) && !Sync(shards[i]))
        return false;
    return true;
  }
};
} // namespace lbm3d::subfiling
#endif
