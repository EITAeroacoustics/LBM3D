// Test-only GNU ld interposition. Count application transfers on the open
// parent, including empty selections. Do not instrument the solver binary.
#include <hdf5.h>
#include <sys/resource.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>

namespace {
using Clock = std::chrono::steady_clock;
Clock::time_point started;
hid_t parent = -1;
int reads, fields, axes;
enum class Kind { Other, Field, Axis };
Kind kind;

// The root also opens the parent for schema attributes. Only the
// transfer pass reads time axes or fields, including empty selections.
} // namespace
extern "C" {
hid_t __real_H5Fopen(char const*, unsigned, hid_t);
hid_t __wrap_H5Fopen(char const* path, unsigned flags, hid_t access) {
  auto base = std::strrchr(path, '/');
  bool trace = access != H5P_DEFAULT && flags == H5F_ACC_RDONLY &&
               !std::strcmp(base ? base + 1 : path, "history.h5");
  auto now = Clock::now();
  auto f = __real_H5Fopen(path, flags, access);
  if (f >= 0 && trace) {
    started = now;
    parent = f;
    reads = fields = axes = 0;
    kind = Kind::Other;
  }
  return f;
}
hid_t __real_H5Dopen2(hid_t, char const*, hid_t);
hid_t __wrap_H5Dopen2(hid_t file, char const* path, hid_t props) {
  if (file == parent)
    kind = std::strstr(path, "/Fields/") ? Kind::Field
           : std::strstr(path, "/Time/") ? Kind::Axis
                                         : Kind::Other;
  return __real_H5Dopen2(file, path, props);
}
herr_t __real_H5Dread(hid_t, hid_t, hid_t, hid_t, hid_t, void*);
herr_t __wrap_H5Dread(hid_t d, hid_t type, hid_t m, hid_t s, hid_t x,
                      void* data) {
  if (parent >= 0) {
    ++reads;
    fields += kind == Kind::Field;
    axes += kind == Kind::Axis;
  }
  return __real_H5Dread(d, type, m, s, x, data);
}
herr_t __real_H5Fclose(hid_t);
herr_t __wrap_H5Fclose(hid_t f) {
  auto status = __real_H5Fclose(f);
  if (f >= 0 && f == parent) {
    parent = -1;
    if (!axes && !fields)
      return status;
    auto seconds =
        std::chrono::duration<double>(Clock::now() - started).count();
    struct rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    auto rank = std::getenv("OMPI_COMM_WORLD_RANK");
    std::fprintf(stderr,
                 "P3_PARENT rank=%s reads=%d fields=%d axes=%d seconds=%.9f "
                 "rss_kib=%ld\n",
                 rank ? rank : "0", reads, fields, axes, seconds,
                 usage.ru_maxrss);
    std::fflush(stderr);
  }
  return status;
}
}
