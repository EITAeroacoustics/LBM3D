#include "RepairImage.H"
#include "Mpio.H"
#include <cstddef>
#include <cstdio>
#include <exception>
#include <vector>

namespace lbm3d::case_io {
// Copy the root in one operation to preserve shared motion objects.
bool CopyRepairImage(char const* input, char const* output) {
  hid_t src = H5Fopen(input, H5F_ACC_RDONLY, H5P_DEFAULT);
  if (src < 0)
    return false;
  // Only the unpublished serial staging image may enter this path. Never
  // re-stamp an archive, even when its previous storage marker is missing.
  archive_io::Properties properties(H5Fget_create_plist(src));
  hsize_t user_block = 0;
  if (properties < 0 || H5Pget_userblock(properties, &user_block) < 0 ||
      !properties.Close() || user_block != 0 ||
      H5Aexists(src, "exaflow_mpio") != 0) {
    std::fprintf(stderr, "Expected a private serial staging image\n");
    H5Fclose(src);
    return false;
  }
  auto const [dst, valid] = archive_io::OpenLocal(output, true);
  if (!valid)
    std::fprintf(stderr, "Cannot create MPIO archive for FW-H repair: %s\n",
                 output);
  bool ok =
      valid && H5Ocopy(src, "/", dst, "/image", H5P_DEFAULT, H5P_DEFAULT) >= 0;
  H5G_info_t group{};
  ok = ok && H5Gget_info_by_name(dst, "/image", &group, H5P_DEFAULT) >= 0;
  std::vector<char> name;
  for (hsize_t i = 0; ok && i < group.nlinks; ++i) {
    auto first = [&](char* name, std::size_t size) {
      return H5Lget_name_by_idx(dst, "/image", H5_INDEX_NAME, H5_ITER_INC, 0,
                                name, size, H5P_DEFAULT);
    };
    auto length = first(nullptr, 0);
    if (length <= 0) {
      ok = false;
      break;
    }
    try {
      name.resize(static_cast<std::size_t>(length) + 1);
    } catch (std::exception const& e) {
      std::fprintf(stderr, "FW-H repair: %s\n", e.what());
      ok = false;
      break;
    }
    hid_t image = H5Gopen2(dst, "/image", H5P_DEFAULT);
    ok = image >= 0 && first(name.data(), name.size()) == length &&
         H5Lmove(image, name.data(), dst, name.data(), H5P_DEFAULT,
                 H5P_DEFAULT) >= 0;
    if (image >= 0)
      ok = H5Gclose(image) >= 0 && ok;
  }
  if (ok)
    ok = H5Ldelete(dst, "/image", H5P_DEFAULT) >= 0;
  ok = H5Fclose(src) >= 0 && ok;
  if (dst >= 0)
    ok = H5Fclose(dst) >= 0 && ok;
  return ok;
}
} // namespace lbm3d::case_io
