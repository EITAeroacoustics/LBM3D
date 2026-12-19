// Repack the private, validated repair image with the production VFD.
// Copy the root in one operation to preserve shared motion objects.
#include "../../Source/CaseIO/Subfiling.H"
#include <vector>

namespace {
bool Pack(char const* input, char const* output) {
  hid_t access = H5Pcreate(H5P_FILE_ACCESS);
  if (access < 0)
    return false;
  bool ready = lbm3d::subfiling::Configure(access, MPI_COMM_SELF);
  hid_t src = ready ? H5Fopen(input, H5F_ACC_RDONLY, H5P_DEFAULT) : -1;
  hid_t dst =
      src >= 0 ? H5Fcreate(output, H5F_ACC_EXCL, H5P_DEFAULT, access) : -1;
  bool ok = H5Pclose(access) >= 0 && dst >= 0 &&
            H5Ocopy(src, "/", dst, "/image", H5P_DEFAULT, H5P_DEFAULT) >= 0;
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
  if (src >= 0)
    ok = H5Fclose(src) >= 0 && ok;
  if (dst >= 0)
    ok = H5Fclose(dst) >= 0 && ok;
  return ok;
}
} // namespace

int main(int argc, char** argv) {
  if (argc != 3)
    return 2;
  int provided = MPI_THREAD_SINGLE;
  if (MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided) !=
      MPI_SUCCESS)
    return 1;
  bool ok = Pack(argv[1], argv[2]);
  return MPI_Finalize() == MPI_SUCCESS && ok ? 0 : 1;
}
