// Repack the private, validated repair image with the production VFD.
// Copy the root in one operation to preserve shared motion objects.
#include "../../Source/CaseIO/Mpio.H"
#include <cstdio>
#include <string_view>
#include <vector>

namespace {
bool Pack(char const* input, char const* output) {
  hid_t src = H5Fopen(input, H5F_ACC_RDONLY, H5P_DEFAULT);
  if (src < 0)
    return false;
  auto const [dst, valid] = lbm3d::archive_io::OpenLocal(output, true);
  if (!valid)
    std::fprintf(stderr, "Cannot create MPIO archive for FW-H repair: %s\n",
                 output);
  bool ok =
      valid && H5Ocopy(src, "/", dst, "/image", H5P_DEFAULT, H5P_DEFAULT) >= 0;
  H5G_info_t group{};
  ok = ok && H5Gget_info_by_name(dst, "/image", &group, H5P_DEFAULT) >= 0;
  for (hsize_t i = 0; ok && i < group.nlinks; ++i) {
    auto first = [&](char* name, size_t size) {
      return H5Lget_name_by_idx(dst, "/image", H5_INDEX_NAME, H5_ITER_INC, 0,
                                name, size, H5P_DEFAULT);
    };
    auto length = first(nullptr, 0);
    if (length <= 0) {
      ok = false;
      break;
    }
    std::vector<char> name(length + 1);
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
} // namespace

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4)
    return 2;
  if (argc == 4 && std::string_view(argv[3]) != "mpio")
    return 2;
  if (MPI_Init(&argc, &argv) != MPI_SUCCESS)
    return 1;
  bool ok = Pack(argv[1], argv[2]);
  return MPI_Finalize() == MPI_SUCCESS && ok ? 0 : 1;
}
