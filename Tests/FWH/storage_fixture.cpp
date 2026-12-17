// Linux-only capacity and output-name race fixture for the test directory.
// No production switches and no disk filling.
#include <fcntl.h>
#include <sys/statvfs.h>
#include <dlfcn.h>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <unistd.h>
extern "C" int statvfs(char const* path, struct statvfs* data) noexcept {
  using Query = int (*)(char const*, struct statvfs*);
  static auto query = reinterpret_cast<Query>(dlsym(RTLD_NEXT, "statvfs"));
  int code = query(path, data);
  auto target = std::getenv("TEST_STORAGE_PARENT");
  if (code || !target || std::strcmp(target, path))
    return code;
  // The storage query runs after the path preflight. Simulate a second
  // job reserving the final name while the first job is still running.
  if (auto output = std::getenv("TEST_RESERVE_OUTPUT")) {
    auto fd = ::open(output, O_CREAT | O_EXCL | O_WRONLY, 0600);
    if (fd >= 0)
      ::close(fd);
    return code;
  }
  auto trigger = std::getenv("TEST_STORAGE_TRIGGER");
  if (trigger && access(trigger, F_OK) != 0)
    return code;
  auto limit = std::getenv("TEST_STORAGE_BYTES");
  if (!limit) {
    errno = EIO;
    return -1;
  }
  data->f_frsize = 1;
  data->f_bavail = std::strtoull(limit, nullptr, 10);
  return 0;
}
