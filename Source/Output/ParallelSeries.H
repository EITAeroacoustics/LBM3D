#ifndef LBM3D_PARALLEL_SERIES_H_
#define LBM3D_PARALLEL_SERIES_H_
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include "../Case/ArchiveCollectives.H"
#include <StagedTextFile.H>
#include <cstdio>
#include <functional>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include "../CaseIO/Subfiling.H"
#include <filesystem>
#include <vector>
#include <string>
#include <type_traits>
#include <cstdint>
#include <algorithm>

namespace lbm3d::series {
namespace mpi = amrex::ParallelDescriptor;
// Only the active archive phase pays for timing. Its failure action may
// unlink private files, but must never enter MPI or close parallel handles.
struct Phase {
  static inline thread_local Phase* active = nullptr;
  Phase* previous = active;
  std::function<void()> cleanup;
  double agreements = 0;
  explicit Phase(std::function<void()> action) : cleanup(std::move(action)) {
    active = this;
  }
  Phase(Phase const&) = delete;
  Phase& operator=(Phase const&) = delete;
  ~Phase() { active = previous; }
};
// A rank that cannot reach the next known rendezvous must not unwind past
// a collective HDF5 operation. Never try to close an MPI file in a destructor.
[[noreturn]] inline void Fail(std::string const& context, int rank) {
  std::fprintf(stderr, "Parallel archive rank=%d: %s\n", rank, context.c_str());
  std::fflush(stderr);
  if (Phase::active)
    Phase::active->cleanup();
  mpi::Abort(1, false);
  std::abort();
}
inline void Check(bool ok, std::string const& context) {
  if (!ok)
    Fail(context, mpi::MyProc());
}
// Only call at unconditional phase boundaries. Propagate the first failing
// rank and its own diagnostic before any rank starts the next phase.
inline void Agree(bool ok, std::string const& context) {
  auto phase = Phase::active;
  double begin = phase ? mpi::second() : 0;
  int const rank = case_io::FirstFailure(!ok);
  if (phase)
    phase->agreements += mpi::second() - begin;
  if (rank != mpi::NProcs())
    Fail(case_io::FailureMessage(rank, context), rank);
}
inline void Group(hid_t f, std::string const& key) {
  auto g = H5Gcreate2(f, key.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
  Check(g >= 0 && H5Gclose(g) >= 0, key);
}
template <class T> inline hid_t Type() {
  if constexpr (std::is_same_v<T, double>)
    return H5T_NATIVE_DOUBLE;
  else if constexpr (std::is_same_v<T, std::uint64_t>)
    return H5T_NATIVE_UINT64;
  else {
    static_assert(std::is_same_v<T, std::int64_t>);
    return H5T_NATIVE_INT64;
  }
}
template <class T>
void Attribute(hid_t obj, std::string const& name, T value,
               bool update = false) {
  auto space = H5Screate(H5S_SCALAR);
  auto t = Type<T>();
  auto a = update ? H5Aopen(obj, name.c_str(), H5P_DEFAULT)
                  : H5Acreate2(obj, name.c_str(), t, space, H5P_DEFAULT,
                               H5P_DEFAULT);
  Check(a >= 0 && H5Awrite(a, t, &value) >= 0 && H5Aclose(a) >= 0 &&
            H5Sclose(space) >= 0,
        name);
}
// Variable-length strings are created in the serial metadata phase.
inline void Text(hid_t obj, std::string const& name, std::string const& value) {
  auto space = H5Screate(H5S_SCALAR), t = H5Tcopy(H5T_C_S1);
  Check(H5Tset_size(t, H5T_VARIABLE) >= 0 && H5Tset_cset(t, H5T_CSET_UTF8) >= 0,
        name);
  auto a = H5Acreate2(obj, name.c_str(), t, space, H5P_DEFAULT, H5P_DEFAULT);
  auto p = value.c_str();
  Check(a >= 0 && H5Awrite(a, t, &p) >= 0 && H5Aclose(a) >= 0 &&
            H5Sclose(space) >= 0 && H5Tclose(t) >= 0,
        name);
}
inline void CheckLinks(hid_t file, std::string const& key) {
  std::size_t end = 0;
  do {
    end = key.find('/', end + 1);
    H5L_info_t link{};
    auto name = key.substr(0, end);
    Check(H5Lget_info(file, name.c_str(), &link, H5P_DEFAULT) >= 0 &&
              link.type == H5L_TYPE_HARD,
          "missing or indirect link " + name);
  } while (end != std::string::npos);
}
class File {
  hid_t file = -1, transfer = -1;
  std::string path;
  bool writable = false;
  bool mpio = false;
  enum class Operation { Read, Create, StartAxis, AppendAxis, ReadAxis };
  void Open(std::string const& name, unsigned mode, case_io::Driver driver) {
    Check(!Active(), "file already open " + path);
    path = name;
    writable = mode != H5F_ACC_RDONLY;
    mpio = driver == case_io::Driver::Mpio;
    auto access = H5Pcreate(H5P_FILE_ACCESS);
    bool const create = mode == H5F_ACC_EXCL;
    bool const valid =
        create || !mpi::IOProcessor() || archive_io::Ready(path, driver);
    Agree(access >= 0 && valid, "file access or invalid HDF5 archive " + path);
    Agree(archive_io::Configure(access, mpi::Communicator(), driver),
          "cannot configure " + std::string(case_io::DriverName(driver)) +
              " for " + path);
    file = create ? archive_io::Create(path.c_str(), mode, access, driver,
                                       mpi::Communicator())
                  : H5Fopen(path.c_str(), mode, access);
    auto close = H5Pclose(access);
    // Scientific writers may issue unequal numbers of rank-local writes.
    // Changing the file driver must not make those transfers collective.
    transfer = H5Pcreate(H5P_DATASET_XFER);
    Agree(file >= 0 && close >= 0 && transfer >= 0, "open " + path);
    Agree(archive_io::Identify(file, driver, create, mpi::Communicator()),
          "archive driver " + path);
  }

  void CloseChecked() {
    Check(Active(), "close " + path);
    auto props = H5Pclose(transfer);
    auto status = H5Fclose(file);
    file = transfer = -1;
    Agree(props >= 0 && status >= 0, "close " + path);
  }

public:
  File() = default;
  File(File const&) = delete;
  File& operator=(File const&) = delete;
  void Create(std::string const& name) {
    Open(name, H5F_ACC_EXCL, case_io::OutputDriver());
  }
  void Append(std::string const& name,
              case_io::Driver driver = case_io::OutputDriver()) {
    Open(name, H5F_ACC_RDWR, driver);
  }
  void Read(std::string const& name, case_io::Driver driver) {
    Open(name, H5F_ACC_RDONLY, driver);
  }
  bool Active() const { return file >= 0; }
  hid_t Id() const { return file; }
  hid_t Transfer() const { return transfer; }
  void End() {
    if (!Active())
      return;
    if (writable)
      Flush();
    CloseFlushed();
  }
  // Only for an explicit collective Flush with no subsequent writes.
  void CloseFlushed() { CloseChecked(); }
  // Each scientific frame owns a complete open/close cycle. After its last
  // group closes, MPIO flushes on collective close. FW-H keeps the separate
  // data and authorization flushes and never uses this path.
  void EndFrame() {
    if (!mpio)
      Flush();
    CloseChecked();
  }
  void Flush() const {
    Check(Active() && writable, "not writable " + path);
    Agree(H5Fflush(file, H5F_SCOPE_GLOBAL) >= 0, "flush " + path);
  }
  enum class Coverage { Partial, Complete };
  template <class T>
  void Rows(std::string const& key, hsize_t total, hsize_t first, hsize_t count,
            hsize_t width, T* data, bool read,
            Coverage coverage = Coverage::Partial) const {
    TransferRows(key, total, first, count, width, data,
                 read ? Operation::Read : Operation::Create, coverage);
  }
  // The logical interval is identical on every rank. Only the I/O rank
  // selects elements, including during append validation.
  template <class T>
  void ReadAxisBlock(std::string const& key, hsize_t i, hsize_t n,
                     T* data) const {
    Check(n && n <= std::numeric_limits<int>::max() / sizeof(T) && data &&
              i + n > i,
          key);
    TransferRows(key, i + n, i, mpi::IOProcessor() ? n : 0, 1, data,
                 Operation::ReadAxis);
    mpi::Bcast(data, int(n * sizeof(T)), MPI_BYTE, mpi::IOProcessorNumber(),
               mpi::Communicator());
  }
  template <class T>
  void WriteAxisBlock(std::string const& key, hsize_t i, hsize_t n,
                      T* data) const {
    Check(n && data && i + n > i, key);
    TransferRows(key, i + n, i, mpi::IOProcessor() ? n : 0, 1, data,
                 i ? Operation::AppendAxis : Operation::StartAxis);
  }
  template <class T>
  T ReadAxis(std::string const& key, hsize_t i, T value) const {
    ReadAxisBlock(key, i, 1, &value);
    return value;
  }
  template <class T>
  void WriteAxis(std::string const& key, hsize_t i, T value) const {
    WriteAxisBlock(key, i, 1, &value);
  }

private:
  // One contiguous interval per rank. All ranks enter, including empty owners.
  template <class T>
  void TransferRows(std::string const& key, hsize_t total, hsize_t first,
                    hsize_t count, hsize_t width, T* data, Operation operation,
                    Coverage coverage = Coverage::Partial) const {
    bool read =
        operation == Operation::Read || operation == Operation::ReadAxis;
    bool axis = operation != Operation::Read && operation != Operation::Create;
    Check(Active() && (read || writable) && width && total && first <= total &&
              count <= total - first && (!count || data),
          "invalid rows " + key);
    hsize_t dims[] = {total, width};
    int rank = width == 1 ? 1 : 2;
    hid_t d = -1;
    if (read || operation == Operation::AppendAxis) {
      if (read)
        CheckLinks(file, key);
      d = H5Dopen2(file, key.c_str(), H5P_DEFAULT);
      Check(d >= 0, key);
      if (read) {
        auto props = H5Dget_create_plist(d);
        Check(props >= 0 && H5Pget_external_count(props) == 0 &&
                  H5Pget_layout(props) != H5D_VIRTUAL && H5Pclose(props) >= 0,
              key + " unexpected external dataset");
      }
      if (!read) {
        auto previous = H5Dget_space(d);
        hsize_t length = 0;
        Check(previous >= 0 && H5Sget_simple_extent_ndims(previous) == 1 &&
                  H5Sget_simple_extent_dims(previous, &length, nullptr) == 1 &&
                  H5Sclose(previous) >= 0 && length == first,
              "non-contiguous append " + key);
        Check(H5Dset_extent(d, dims) >= 0, key);
      }
    } else {
      hsize_t unlimited = H5S_UNLIMITED, chunk = 256;
      auto s = H5Screate_simple(rank, dims, axis ? &unlimited : nullptr);
      auto p = H5Pcreate(H5P_DATASET_CREATE);
      if (axis)
        Check(H5Pset_chunk(p, 1, &chunk) >= 0 &&
                  H5Pset_alloc_time(p, H5D_ALLOC_TIME_EARLY) >= 0,
              key);
      // Only disjoint, exhaustive writes can omit initialization. Extendible
      // axes and ordinary row selections retain the HDF5 default.
      if (operation == Operation::Create && coverage == Coverage::Complete)
        Check(H5Pset_fill_time(p, H5D_FILL_TIME_NEVER) >= 0, key);
      d = H5Dcreate2(file, key.c_str(), Type<T>(), s, H5P_DEFAULT, p,
                     H5P_DEFAULT);
      Check(d >= 0 && H5Pclose(p) >= 0 && H5Sclose(s) >= 0, key);
    }
    auto s = H5Dget_space(d), t = H5Dget_type(d);
    hsize_t actual[2] = {0, 1};
    Check(H5Sget_simple_extent_ndims(s) == rank &&
              H5Sget_simple_extent_dims(s, actual, nullptr) == rank &&
              (axis ? actual[0] >= total : actual[0] == total) &&
              actual[1] == width && H5Tequal(t, Type<T>()) > 0 &&
              H5Tclose(t) >= 0,
          key);
    hsize_t size = std::max<hsize_t>(1, count * width), offset[] = {first, 0},
            length[] = {count, width};
    auto m = H5Screate_simple(1, &size, nullptr);
    bool selected =
        m >= 0 && (count ? H5Sselect_hyperslab(s, H5S_SELECT_SET, offset,
                                               nullptr, length, nullptr) >= 0
                         : (H5Sselect_none(s) >= 0 && H5Sselect_none(m) >= 0));
    Agree(selected, "selection " + key);
    T dummy{};
    if (!count)
      data = &dummy;
    auto status = read ? H5Dread(d, Type<T>(), m, s, transfer, data)
                       : H5Dwrite(d, Type<T>(), m, s, transfer, data);
    auto memory = H5Sclose(m);
    auto space = H5Sclose(s);
    auto dataset = H5Dclose(d);
    Agree(status >= 0 && memory >= 0 && space >= 0 && dataset >= 0,
          (read ? "read " : "write ") + key);
  }
};
} // namespace lbm3d::series
#endif
