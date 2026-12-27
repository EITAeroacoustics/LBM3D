// Linked only to the disposable regression executable via GNU ld --wrap.
// Arm after an authorized checkpoint, including at the next full batch.
#include <hdf5.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
namespace {
bool armed = false;
bool data_flushed = false, count_written = false;
herr_t Result(char const* point, herr_t status) {
  if (armed && status >= 0 &&
      !std::strcmp(std::getenv("P3_TEST_POINT"), point)) {
    std::fprintf(stderr, "P3_INJECT %s\n", point);
    std::fflush(stderr);
    armed = false;
    return -1;
  }
  return status;
}
} // namespace
extern "C" {
// Track the actual marker write so a third flush (e.g. final seal) cannot
// accidentally stand in for the second flush of a batch.
herr_t __real_H5Awrite(hid_t, hid_t, void const*);
herr_t __wrap_H5Awrite(hid_t a, hid_t type, void const* value) {
  auto status = __real_H5Awrite(a, type, value);
  if (armed && data_flushed && status >= 0) {
    char name[32]{};
    if (H5Aget_name(a, sizeof(name), name) > 0 &&
        !std::strcmp(name, "committed_count"))
      count_written = true;
  }
  return status;
}
hid_t __real_H5Dcreate2(hid_t, char const*, hid_t, hid_t, hid_t, hid_t, hid_t);
hid_t __wrap_H5Dcreate2(hid_t f, char const* name, hid_t t, hid_t s, hid_t lc,
                        hid_t dc, hid_t da) {
  auto d = __real_H5Dcreate2(f, name, t, s, lc, dc, da);
  auto rank = std::getenv("OMPI_COMM_WORLD_RANK");
  auto target = std::getenv("P3_TEST_RANK");
  auto frame = std::getenv("P3_TEST_FULL_BATCH")
                   ? "/Surfaces/envelope/Fields/00000015/density"
                   : "/Surfaces/envelope/Fields/00000002/density";
  if (rank && target && std::getenv("P3_TEST_POINT") &&
      !std::strcmp(rank, target) && !std::strcmp(name, frame))
    armed = true;
  return d;
}
herr_t __real_H5Sselect_hyperslab(hid_t, H5S_seloper_t, hsize_t const*,
                                  hsize_t const*, hsize_t const*,
                                  hsize_t const*);
herr_t __wrap_H5Sselect_hyperslab(hid_t s, H5S_seloper_t op,
                                  hsize_t const* offset, hsize_t const* stride,
                                  hsize_t const* n, hsize_t const* block) {
  return Result("selection",
                __real_H5Sselect_hyperslab(s, op, offset, stride, n, block));
}
herr_t __real_H5Dwrite(hid_t, hid_t, hid_t, hid_t, hid_t, void const*);
herr_t __wrap_H5Dwrite(hid_t d, hid_t type, hid_t memory, hid_t space,
                       hid_t transfer, void const* data) {
  return Result("write",
                __real_H5Dwrite(d, type, memory, space, transfer, data));
}
herr_t __real_H5Fflush(hid_t, H5F_scope_t);
herr_t __wrap_H5Fflush(hid_t f, H5F_scope_t scope) {
  // Race the checkpoint publisher only once its directory exists. Field
  // creation can precede this checkpoint by several sampling steps.
  if (armed && !std::strcmp(std::getenv("P3_TEST_POINT"), "marker")) {
    auto file = std::fopen("state_4/Complete", "wx");
    if (file) {
      std::fputs("protected", file);
      std::fclose(file);
    }
    armed = false;
  }
  auto status = __real_H5Fflush(f, scope);
  if (armed && status >= 0 &&
      !std::strcmp(std::getenv("P3_TEST_POINT"), "commit")) {
    if (data_flushed) {
      if (count_written)
        return Result("commit", status);
      armed = false;
    }
    data_flushed = true;
  }
  return Result("flush", status);
}
herr_t __real_H5Fclose(hid_t);
herr_t __wrap_H5Fclose(hid_t f) { return Result("close", __real_H5Fclose(f)); }
}
