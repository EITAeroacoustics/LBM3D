#ifndef LBM3D_MPIO_H_
#define LBM3D_MPIO_H_
#include "ArchiveDriver.H"
#include "ArchiveIO.H"
#include <hdf5.h>
#include <utility>

namespace lbm3d::archive_io {
using case_io::Driver;

// Only local metadata handles may unwind. Close explicitly on every
// successful path so a failed release prevents publication. Never retry a
// close and never let an exception close a parallel file or dataset.
template <auto Release> class Metadata {
  hid_t id;

public:
  explicit Metadata(hid_t value) : id(value) {}
  Metadata(Metadata const&) = delete;
  Metadata& operator=(Metadata const&) = delete;
  ~Metadata() { (void)Close(); }
  operator hid_t() const { return id; }
  [[nodiscard]] bool Close() {
    return id < 0 || Release(std::exchange(id, hid_t(-1))) >= 0;
  }
};
using Space = Metadata<H5Sclose>;
using Properties = Metadata<H5Pclose>;
using Attribute = Metadata<H5Aclose>;
using DataType = Metadata<H5Tclose>;

inline bool Configure(hid_t access, MPI_Comm comm) {
  return H5Pset_fapl_mpio(access, comm, MPI_INFO_NULL) >= 0;
}
inline bool PrepareCreation(hid_t props) {
  return props >= 0 && H5Pset_userblock(props, user_block) >= 0;
}

// Validate the local access property list before any directory is created.
// The caller converts a failure into a common decision on the AMReX ranks.
inline bool Probe(Driver driver) {
  Properties access(H5Pcreate(H5P_FILE_ACCESS));
  bool const ok =
      driver == Driver::Mpio && access >= 0 && Configure(access, MPI_COMM_SELF);
  return access.Close() && ok;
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
  Properties access(H5Pcreate(H5P_FILE_ACCESS));
  Properties props(create ? H5Pcreate(H5P_FILE_CREATE) : -1);
  bool const prepared = driver == Driver::Mpio && access >= 0 &&
                        (!create || PrepareCreation(props));
  hid_t file = -1;
  if (agree(prepared) && agree(Configure(access, comm)))
    file = create ? H5Fcreate(path, mode, props, access)
                  : H5Fopen(path, mode, access);
  // Never close a parallel file locally after a partial collective open.
  bool ok = access >= 0 && access.Close();
  ok &= props.Close();
  return {file, ok};
}
template <class Agree>
inline bool IdentifyWith(hid_t file, bool creating, Agree agree) {
  constexpr auto name = "exaflow_mpio";
  constexpr unsigned char generation = 2;
  unsigned char value = creating ? generation : 0;
  Space scalar(creating ? H5Screate(H5S_SCALAR) : -1);
  if (creating && !agree(scalar >= 0))
    return false;
  Attribute attr(creating ? H5Acreate2(file, name, H5T_STD_U8LE, scalar,
                                       H5P_DEFAULT, H5P_DEFAULT)
                          : H5Aopen(file, name, H5P_DEFAULT));
  Space stored(!creating && attr >= 0 ? H5Aget_space(attr) : -1);
  auto space = creating ? hid_t(scalar) : hid_t(stored);
  bool ok =
      attr >= 0 && space >= 0 && H5Sget_simple_extent_type(space) == H5S_SCALAR;
  if (ok && !creating) {
    DataType type(H5Aget_type(attr));
    ok = type >= 0 && H5Tequal(type, H5T_STD_U8LE) > 0;
    ok &= type.Close();
  }
  if (creating)
    ok = agree(ok);
  if (ok)
    ok = (creating ? H5Awrite(attr, H5T_NATIVE_UCHAR, &value)
                   : H5Aread(attr, H5T_NATIVE_UCHAR, &value)) >= 0 &&
         value == generation;
  ok &= attr.Close();
  ok &= stored.Close();
  ok &= scalar.Close();
  return ok;
}
inline bool Identify(hid_t file, bool creating) {
  return IdentifyWith(file, creating, [](bool ok) { return ok; });
}

// A local reader or repair tool owns any returned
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

} // namespace lbm3d::archive_io
#endif
