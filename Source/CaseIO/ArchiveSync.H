#ifndef LBM3D_ARCHIVE_SYNC_H_
#define LBM3D_ARCHIVE_SYNC_H_

#include "BlockArchive.H"
#include <AMReX.H>
#include <algorithm>
#include <array>
#include <cstdint>
#include <istream>
#include <stdexcept>
#include <string>
#include <fcntl.h>
#include <unistd.h>

namespace lbm3d::case_io {
// Keep fixed-size totals, not a trace per file. Components are nested
// inside the existing stage timers. All times are local to the reporting rank.
struct SyncTime {
  double open = 0, wait = 0, close = 0, longest = 0;
};

// Each file has one sync owner. Contents must be final and flushed before
// entry. The I/O rank need not be the rank that wrote the FAB header.
inline double Sync(std::string const& name, bool directory = false,
                   SyncTime* stats = nullptr) {
  auto start = amrex::second();
  int flags = O_RDONLY | O_NONBLOCK | O_CLOEXEC;
  flags |= directory ? O_DIRECTORY : O_NOFOLLOW;
  int fd = ::open(name.c_str(), flags);
  if (fd < 0)
    throw std::runtime_error("cannot open for sync " + name);
  auto opened = amrex::second();
  int const done = ::fsync(fd);
  auto synced = amrex::second();
  int const closed = ::close(fd);
  auto end = amrex::second();
  if (done || closed)
    throw std::runtime_error("failed to persist " + name);
  if (stats) {
    stats->open += opened - start;
    stats->wait += synced - opened;
    stats->longest = std::max(stats->longest, synced - opened);
    stats->close += end - synced;
  }
  return end - start;
}

// Write has no per-file close status. Check the actual bytes against the
// in-memory digests before publishing. This is a bounded verification pass,
// not a second format for serializing or restoring fields.
inline std::uint64_t StreamDigest(std::istream& in, std::uint64_t length,
                                  double* reads = nullptr) {
  std::array<char, 65536> scratch;
  std::uint64_t digest = Digest("", 0);
  while (length) {
    auto n = std::min<std::uint64_t>(length, scratch.size());
    double t = reads ? amrex::second() : 0;
    if (!in.read(scratch.data(), n))
      throw std::runtime_error("short archive read");
    if (reads)
      *reads += amrex::second() - t;
    digest = Digest(scratch.data(), n, digest);
    length -= n;
  }
  return digest;
}

} // namespace lbm3d::case_io
#endif
