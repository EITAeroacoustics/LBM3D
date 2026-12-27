#ifndef LBM3D_MPIO_H_
#define LBM3D_MPIO_H_
#include "ArchiveDriver.H"
#include <hdf5.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace lbm3d::archive_io {
using case_io::Driver;

// The user block distinguishes the archive before H5Fopen. The identity
// attribute below must also match before any payload is consumed.
constexpr hsize_t user_block = 512;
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
inline bool Configure(hid_t access, MPI_Comm comm) {
  return H5Pset_fapl_mpio(access, comm, MPI_INFO_NULL) >= 0;
}
inline bool PrepareCreation(hid_t props) {
  return props >= 0 && H5Pset_userblock(props, user_block) >= 0;
}

struct OpenResult {
  hid_t file;
  bool properties_closed;
};

// The caller owns the communicator and the error policy. Both operations
// below can enter MPI, so vote before configuring and again before opening.
template <class Agree>
inline OpenResult OpenWith(char const* path, unsigned mode, Driver driver,
                           MPI_Comm comm, Agree agree) {
  bool const create = mode == H5F_ACC_EXCL;
  auto access = H5Pcreate(H5P_FILE_ACCESS);
  auto props = create ? H5Pcreate(H5P_FILE_CREATE) : H5P_DEFAULT;
  bool const prepared = driver == Driver::Mpio && access >= 0 &&
                        (!create || PrepareCreation(props));
  hid_t file = -1;
  if (agree(prepared) && agree(Configure(access, comm)))
    file = create ? H5Fcreate(path, mode, props, access)
                  : H5Fopen(path, mode, access);
  // Never close a parallel file locally after a partial collective open.
  bool ok = access >= 0 && H5Pclose(access) >= 0;
  if (create && props >= 0)
    ok &= H5Pclose(props) >= 0;
  return {file, ok};
}
template <class Agree>
inline bool IdentifyWith(hid_t file, bool creating, Agree agree) {
  constexpr auto name = "exaflow_mpio";
  unsigned char value = creating ? 1 : 0;
  auto space = creating ? H5Screate(H5S_SCALAR) : hid_t(-1);
  if (creating && !agree(space >= 0)) {
    if (space >= 0)
      H5Sclose(space);
    return false;
  }
  auto attr = creating ? H5Acreate2(file, name, H5T_STD_U8LE, space,
                                    H5P_DEFAULT, H5P_DEFAULT)
                       : H5Aopen(file, name, H5P_DEFAULT);
  if (!creating && attr >= 0)
    space = H5Aget_space(attr);
  bool ok =
      attr >= 0 && space >= 0 && H5Sget_simple_extent_type(space) == H5S_SCALAR;
  if (ok && !creating) {
    auto type = H5Aget_type(attr);
    ok = type >= 0 && H5Tequal(type, H5T_STD_U8LE) > 0;
    if (type >= 0)
      ok = H5Tclose(type) >= 0 && ok;
  }
  if (creating)
    ok = agree(ok);
  if (ok)
    ok = (creating ? H5Awrite(attr, H5T_NATIVE_UCHAR, &value)
                   : H5Aread(attr, H5T_NATIVE_UCHAR, &value)) >= 0 &&
         value == 1;
  if (attr >= 0)
    ok = H5Aclose(attr) >= 0 && ok;
  if (space >= 0)
    ok = H5Sclose(space) >= 0 && ok;
  return ok;
}
inline bool Identify(hid_t file, bool creating) {
  return IdentifyWith(file, creating, [](bool ok) { return ok; });
}

// Standalone tools have no AMReX runtime. The caller owns any returned
// handle even if the identity check failed, and must report close failures.
struct LocalResult {
  hid_t file;
  bool valid;
};
inline LocalResult OpenLocal(char const* path, bool create) {
  if (!create && !Ready(path))
    return {-1, false};
  auto const [file, closed] =
      OpenWith(path, create ? H5F_ACC_EXCL : H5F_ACC_RDONLY, Driver::Mpio,
               MPI_COMM_SELF, [](bool ok) { return ok; });
  return {file, closed && file >= 0 && Identify(file, create)};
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
