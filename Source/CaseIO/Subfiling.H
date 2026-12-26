#ifndef LBM3D_SUBFILING_H_
#define LBM3D_SUBFILING_H_
#include "ArchiveDriver.H"
#include "Subfiles.H"
#include <hdf5.h>
#include <array>

namespace lbm3d::archive_io {
using case_io::Driver;

inline bool Available(Driver driver) {
  if (driver == Driver::Mpio)
    return true;
#if defined(H5_HAVE_SUBFILING_VFD) && !defined(LBM_DISABLE_SUBFILING)
  int level = MPI_THREAD_SINGLE;
  return MPI_Query_thread(&level) == MPI_SUCCESS &&
         level == MPI_THREAD_MULTIPLE;
#else
  return false;
#endif
}

// Use the caller's communicator, including MPI_COMM_SELF for local readers.
// All members must agree on the driver before HDF5 duplicates the communicator.
inline bool Agreed(MPI_Comm comm, Driver driver) {
  int local = Available(driver) ? (driver == Driver::Mpio ? 1 : 2) : 4;
  if (comm == MPI_COMM_SELF)
    return local != 4;
  int mask = 0;
  return MPI_Allreduce(&local, &mask, 1, MPI_INT, MPI_BOR, comm) ==
             MPI_SUCCESS &&
         (mask == 1 || mask == 2);
}
inline bool Configure(hid_t access, MPI_Comm comm, Driver driver) {
  if (!Agreed(comm, driver))
    return false;
  if (driver == Driver::Mpio)
    return H5Pset_fapl_mpio(access, comm, MPI_INFO_NULL) >= 0;
#if defined(H5_HAVE_SUBFILING_VFD) && !defined(LBM_DISABLE_SUBFILING)
  return H5Pset_mpi_params(access, comm, MPI_INFO_NULL) >= 0 &&
         H5Pset_fapl_subfiling(access, nullptr) >= 0;
#else
  return false;
#endif
}

// Reserve the smallest HDF5 user block. Its signature offset lets readers
// select a VFD before H5Fopen without attempting to open an incomplete stub.
constexpr hsize_t user_block = 512;
inline Driver Detect(std::filesystem::path const& path) {
  constexpr std::array<unsigned char, 8> signature{137, 'H', 'D', 'F',
                                                   13,  10,  26,  10};
  struct stat st{};
  if (::lstat(path.c_str(), &st) || !S_ISREG(st.st_mode))
    return Driver::Subfiling;
  std::array<unsigned char, user_block + 8> header{};
  std::ifstream input(path, std::ios::binary);
  if (input.read(reinterpret_cast<char*>(header.data()), header.size()) &&
      !std::equal(signature.begin(), signature.end(), header.begin()) &&
      std::equal(signature.begin(), signature.end(),
                 header.begin() + user_block))
    return Driver::Mpio;
  return Driver::Subfiling;
}
inline bool Ready(std::filesystem::path const& path, Driver driver,
                  int rank = 0, int ranks = 1) {
  return driver == Driver::Mpio ? Detect(path) == driver
                                : subfiling::Files{}.Load(path, rank, ranks);
}
inline bool AllReady(bool ok, MPI_Comm comm) {
  if (comm == MPI_COMM_SELF)
    return ok;
  int failed = !ok;
  return MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, comm) ==
             MPI_SUCCESS &&
         !failed;
}
inline hid_t Create(char const* path, unsigned mode, hid_t access,
                    Driver driver, MPI_Comm comm) {
  if (driver == Driver::Subfiling)
    return H5Fcreate(path, mode, H5P_DEFAULT, access);
  auto props = H5Pcreate(H5P_FILE_CREATE);
  auto file =
      AllReady(props >= 0 && H5Pset_userblock(props, user_block) >= 0, comm)
          ? H5Fcreate(path, mode, props, access)
          : hid_t(-1);
  // The caller agrees on the result before accessing the file.
  if (props >= 0 && H5Pclose(props) < 0)
    return -1;
  return file;
}
template <class Agree>
inline bool IdentifyWith(hid_t file, Driver driver, bool creating,
                         Agree agree) {
  if (driver == Driver::Subfiling)
    return true;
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
inline bool Identify(hid_t file, Driver driver, bool creating, MPI_Comm comm) {
  return IdentifyWith(file, driver, creating,
                      [comm](bool ok) { return AllReady(ok, comm); });
}
inline bool FitsLimit(std::filesystem::path const& path, std::uint64_t bytes,
                      Driver driver) {
  if (driver == Driver::Subfiling)
    return subfiling::Files::FitsLimit(path, bytes);
  struct rlimit limit{};
  return !::getrlimit(RLIMIT_FSIZE, &limit) &&
         (limit.rlim_cur == RLIM_INFINITY ||
          (limit.rlim_cur >= user_block &&
           bytes <= limit.rlim_cur - user_block));
}
inline bool Persist(std::filesystem::path const& path, int rank, int ranks,
                    Driver driver, int held = -1) {
  return driver == Driver::Mpio
             ? (rank != 0 || subfiling::Files::Sync(path))
             : subfiling::Files{}.Persist(path, rank, ranks, held);
}
} // namespace lbm3d::archive_io
#endif
