#include "ParallelSeries.H"
#include "Hdf5Storage.H"
#include <ArchiveCollectives.H>
#include <AMReX_ParallelDescriptor.H>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace lbm3d::series {
namespace mpi = amrex::ParallelDescriptor;
namespace io = archive_io;
static_assert(std::is_same_v<hid_t, std::int64_t>);
static_assert(sizeof(hsize_t) == sizeof(Dimension));
static_assert(sizeof(double) == 8 && sizeof(int) == 4);

struct Native {
  static Location Bind(hid_t id) {
    Location location;
    location.id = id;
    return location;
  }
  static hid_t Id(Location location) { return location.id; }
  static hid_t Type(Scalar kind) {
    switch (kind) {
    case Scalar::Float64:
      return H5T_NATIVE_DOUBLE;
    case Scalar::Int32:
      return H5T_NATIVE_INT32;
    case Scalar::UInt8:
      return H5T_NATIVE_UINT8;
    case Scalar::Int64:
      return H5T_NATIVE_INT64;
    case Scalar::UInt64:
      return H5T_NATIVE_UINT64;
    }
    amrex::Abort("Invalid series scalar type");
    return -1;
  }
};

// A rank that cannot reach the next rendezvous must not unwind past an
// operation involving other ranks. Only the owner can discard private files.
[[noreturn]] void Fail(std::string const& context, int rank) {
  std::fprintf(stderr, "Parallel archive rank=%d: %s\n", rank, context.c_str());
  std::fflush(stderr);
  if (Phase::active)
    Phase::active->cleanup();
  mpi::Abort(1, false);
  std::abort();
}
void Check(bool ok, std::string const& context) {
  if (!ok)
    Fail(context, mpi::MyProc());
}
void Agree(bool ok, std::string const& context) {
  auto phase = Phase::active;
  double begin = phase ? mpi::second() : 0;
  int const rank = case_io::FirstFailure(!ok);
  if (phase)
    phase->agreements += mpi::second() - begin;
  if (rank != mpi::NProcs())
    Fail(case_io::FailureMessage(rank, context), rank);
}

Location OpenGroup(Location parent, std::string const& key, bool create) {
  auto f = Native::Id(parent);
  auto g =
      create ? H5Gcreate2(f, key.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT)
             : H5Gopen2(f, key.c_str(), H5P_DEFAULT);
  Check(g >= 0, key);
  return Native::Bind(g);
}
bool CloseGroup(Location group) { return H5Gclose(Native::Id(group)) >= 0; }
void EndGroup(Location group) { Check(CloseGroup(group), "close group"); }
void Group(Location parent, std::string const& key) {
  EndGroup(OpenGroup(parent, key, true));
}

void CheckLinks(Location root, std::string const& key) {
  std::size_t end = 0;
  do {
    end = key.find('/', end + 1);
    H5L_info_t link{};
    auto name = key.substr(0, end);
    Check(H5Lget_info(Native::Id(root), name.c_str(), &link, H5P_DEFAULT) >=
                  0 &&
              link.type == H5L_TYPE_HARD,
          "missing or indirect link " + name);
  } while (end != std::string::npos);
}
Dimension LinkCount(Location root, std::string const& key) {
  H5G_info_t info{};
  Check(H5Gget_info_by_name(Native::Id(root), key.c_str(), &info,
                            H5P_DEFAULT) >= 0,
        key);
  return info.nlinks;
}
void LinkObject(Location from, std::string const& key, Location to,
                std::string const& link) {
  Check(H5Lcreate_hard(Native::Id(from), key.c_str(), Native::Id(to),
                       link.c_str(), H5P_DEFAULT, H5P_DEFAULT) >= 0,
        key);
}
bool SameObject(Location from, std::string const& key, Location to,
                std::string const& link) {
  auto info = [](Location root, std::string const& name) {
    H5O_info_t result{};
    Check(H5Oget_info_by_name(Native::Id(root), name.c_str(), &result,
                              H5O_INFO_BASIC, H5P_DEFAULT) >= 0,
          name);
    return result;
  };
  auto a = info(from, key), b = info(to, link);
  return std::memcmp(&a.token, &b.token, sizeof(a.token)) == 0;
}
bool HasAttribute(Location object, std::string const& key) {
  return H5Aexists(Native::Id(object), key.c_str()) > 0;
}

namespace {
// Preserve the file type independently of the host representation. Only
// metadata on the single-rank path uses variable-length strings.
bool PutAttribute(Location object, std::string const& key, hid_t stored,
                  hid_t memory, void const* data, bool update, bool triple) {
  hsize_t n = 3;
  io::Space space(triple ? H5Screate_simple(1, &n, nullptr)
                         : H5Screate(H5S_SCALAR));
  if (space < 0)
    return false;
  auto root = Native::Id(object);
  io::Attribute attr(update ? H5Aopen(root, key.c_str(), H5P_DEFAULT)
                            : H5Acreate2(root, key.c_str(), stored, space,
                                         H5P_DEFAULT, H5P_DEFAULT));
  bool ok = attr >= 0 && H5Awrite(attr, memory, data) >= 0;
  ok &= attr.Close();
  ok &= space.Close();
  return ok;
}

template <class Read>
void ReadAttribute(Location object, std::string const& key, bool triple,
                   Read read) {
  io::Attribute attr(H5Aopen(Native::Id(object), key.c_str(), H5P_DEFAULT));
  Check(attr >= 0, key);
  io::Space space(H5Aget_space(attr));
  io::DataType type(H5Aget_type(attr));
  bool ok = space >= 0 && type >= 0 &&
            (triple ? H5Sget_simple_extent_ndims(space) == 1 &&
                          H5Sget_simple_extent_npoints(space) == 3
                    : H5Sget_simple_extent_type(space) == H5S_SCALAR) &&
            read(hid_t(attr), hid_t(type));
  ok &= type.Close();
  ok &= space.Close();
  ok &= attr.Close();
  Check(ok, key);
}
} // namespace

bool detail::Put(Location object, std::string const& key, Scalar kind,
                 void const* value, bool update) {
  auto type = Native::Type(kind);
  return PutAttribute(object, key, type, type, value, update, false);
}
void WriteTriple(Location object, std::string const& key,
                 TripleValue const& value) {
  Check(PutAttribute(object, key, H5T_IEEE_F64LE, H5T_NATIVE_DOUBLE,
                     value.data(), false, true),
        key);
}
void Text(Location object, std::string const& key, std::string const& value) {
  io::DataType type(H5Tcopy(H5T_C_S1));
  auto p = value.c_str();
  bool const ok = type >= 0 && H5Tset_size(type, H5T_VARIABLE) >= 0 &&
                  H5Tset_cset(type, H5T_CSET_UTF8) >= 0 &&
                  PutAttribute(object, key, type, type, &p, false, false);
  Check(type.Close() && ok, key);
}
void detail::Read(Location object, std::string const& key, Scalar kind,
                  void* value) {
  auto type = Native::Type(kind);
  ReadAttribute(object, key, false, [&](hid_t attr, hid_t stored) {
    return H5Tequal(stored, type) > 0 && H5Aread(attr, type, value) >= 0;
  });
}
TripleValue detail::ReadTriple(Location object, std::string const& key) {
  TripleValue value{};
  ReadAttribute(object, key, true, [&](hid_t attr, hid_t stored) {
    return H5Tequal(stored, H5T_IEEE_F64LE) > 0 &&
           H5Aread(attr, H5T_NATIVE_DOUBLE, value.data()) >= 0;
  });
  return value;
}
std::string detail::ReadText(Location object, std::string const& key) {
  std::string value;
  ReadAttribute(object, key, false, [&](hid_t attr, hid_t stored) {
    char* p = nullptr;
    if (H5Tis_variable_str(stored) <= 0 ||
        H5Tget_cset(stored) != H5T_CSET_UTF8 || H5Aread(attr, stored, &p) < 0 ||
        !p)
      return false;
    bool ok = true;
    try {
      value = p;
    } catch (...) {
      ok = false;
    }
    return H5free_memory(p) >= 0 && ok;
  });
  return value;
}

LocalFile::LocalFile(std::string const& name, bool read, case_io::Driver driver)
    : path(name), creating(!read) {
  auto const result =
      io::OpenWith(path.c_str(), read ? H5F_ACC_RDONLY : H5F_ACC_EXCL, driver,
                   MPI_COMM_SELF, [](bool ok) { return ok; });
  file = result.file;
  properties_closed = result.properties_closed;
}
Location LocalFile::Identify() const {
  Check(properties_closed && Active(), path);
  Check(io::Identify(file, creating), path + " invalid MPIO storage marker");
  return Native::Bind(file);
}
void LocalFile::Close() {
  Check(Active() && H5Fclose(std::exchange(file, -1)) >= 0, path);
}

void File::Open(std::string const& name, Mode mode, case_io::Driver driver) {
  Check(!Active(), "file already open " + path);
  path = name;
  writable = mode != Mode::Read;
  bool const create = mode == Mode::Create;
  if (!create)
    Agree(!mpi::IOProcessor() || io::Ready(path),
          "expected a single MPIO archive " + path);
  auto agree = [&](bool ok) {
    Agree(ok, "prepare HDF5 MPIO archive " + path);
    return true;
  };
  unsigned flags = create     ? H5F_ACC_EXCL
                   : writable ? H5F_ACC_RDWR
                              : H5F_ACC_RDONLY;
  auto const opened =
      io::OpenWith(path.c_str(), flags, driver, mpi::Communicator(), agree);
  file = opened.file;
  transfer = H5Pcreate(H5P_DATASET_XFER);
  Agree(file >= 0 && opened.properties_closed && transfer >= 0, "open " + path);
  Agree(io::IdentifyWith(file, create, agree), "archive identity " + path);
}
Location File::Root() const {
  Check(Active(), "file not open " + path);
  return Native::Bind(file);
}
void File::CloseChecked() {
  Check(Active(), "close " + path);
  auto props = H5Pclose(transfer);
  auto status = H5Fclose(file);
  file = transfer = -1;
  Agree(props >= 0 && status >= 0, "close " + path);
}
void File::End() {
  if (!Active())
    return;
  if (writable)
    Flush();
  CloseFlushed();
}
void File::Flush() const {
  Check(Active() && writable, "not writable " + path);
  Agree(H5Fflush(file, H5F_SCOPE_GLOBAL) >= 0, "flush " + path);
}

void File::Axis(std::string const& key, Dimension i, Dimension n, Scalar type,
                void* data, bool read) const {
  Check(n && data && i <= std::numeric_limits<Dimension>::max() - n &&
            (!read || n <= std::numeric_limits<int>::max() / Width(type)),
        key);
  auto operation = read ? Operation::ReadAxis
                   : i  ? Operation::AppendAxis
                        : Operation::StartAxis;
  // All ranks agree on the global interval. Only the I/O rank transfers it.
  TransferRows(key, i + n, i, mpi::IOProcessor() ? n : 0, 1, type, data,
               operation, Coverage::Partial);
  if (read)
    mpi::Bcast(static_cast<char*>(data), int(n * Width(type)),
               mpi::IOProcessorNumber());
}

void File::TransferRows(std::string const& key, Dimension total,
                        Dimension first, Dimension count, Dimension width,
                        Scalar type, void* data, Operation operation,
                        Coverage coverage) const {
  bool const read =
      operation == Operation::Read || operation == Operation::ReadAxis;
  bool const axis =
      operation != Operation::Read && operation != Operation::Create;
  Check(Active() && (read || writable) && width && total && first <= total &&
            count <= total - first && (!count || data) &&
            count <=
                std::numeric_limits<std::size_t>::max() / Width(type) / width,
        "invalid rows " + key);
  hsize_t dims[] = {total, width};
  auto native = Native::Type(type);
  hid_t dataset;
  if (read || operation == Operation::AppendAxis) {
    if (read)
      CheckLinks(Root(), key);
    dataset = H5Dopen2(file, key.c_str(), H5P_DEFAULT);
    Check(dataset >= 0, key);
    if (read) {
      io::Properties props(H5Dget_create_plist(dataset));
      bool const valid = props >= 0 && H5Pget_external_count(props) == 0 &&
                         H5Pget_layout(props) != H5D_VIRTUAL;
      Check(props.Close() && valid, key + " unexpected external dataset");
    } else {
      io::Space previous(H5Dget_space(dataset));
      bool const valid =
          io::Matches(dataset, previous, native, first, 1, io::Extent::Exact);
      Check(previous.Close() && valid, "non-contiguous append " + key);
      Check(H5Dset_extent(dataset, dims) >= 0, key);
    }
  } else {
    auto layout = axis                             ? io::Layout::Axis
                  : coverage == Coverage::Complete ? io::Layout::Complete
                                                   : io::Layout::Partial;
    dataset = io::CreateDataset(file, key.c_str(), native,
                                {dims, width == 1 ? 1u : 2u}, layout);
    Check(dataset >= 0, key);
  }
  io::Space space(H5Dget_space(dataset));
  Check(io::Matches(dataset, space, native, total, width,
                    axis ? io::Extent::Minimum : io::Extent::Exact),
        key);
  io::Space memory(io::MemorySpace(count * width));
  Agree(memory >= 0 && io::SelectRows(space, first, count, width),
        "selection " + key);
  std::uint64_t dummy{};
  if (!count)
    data = &dummy;
  io::Selection view{dataset, native, memory, space, transfer};
  bool ok = read ? view.Read(data) : view.Write(data);
  ok &= memory.Close();
  ok &= space.Close();
  ok &= H5Dclose(dataset) >= 0;
  Agree(ok, (read ? "read " : "write ") + key);
}

void Dataset::Create(File const& owner, Location group, char const* name,
                     Scalar kind, std::span<Dimension const> shape) {
  std::array<hsize_t, 4> dims{};
  Check(!Active() && owner.Active() && owner.writable && !shape.empty() &&
            shape.size() <= dims.size() &&
            std::all_of(shape.begin() + 1, shape.end(),
                        [](Dimension n) { return n > 0; }),
        "invalid dataset shape");
  std::copy(shape.begin(), shape.end(), dims.begin());
  type = kind;
  transfer = owner.transfer;
  dimensions = {};
  std::copy(shape.begin(), shape.end(), dimensions.begin());
  if (shape.size() == 1)
    dimensions[1] = 1;
  dataset =
      io::CreateDataset(Native::Id(group), name, Native::Type(type),
                        {dims.data(), shape.size()}, io::Layout::Complete);
  Check(Active(), name);
  space = H5Dget_space(dataset);
  Check(space >= 0, name);
}

void Dataset::WriteRows(Dimension first, Dimension count, void const* data) {
  auto const [rows, columns, depth, components] = dimensions;
  Check(Active() && depth == 0 && components == 0 && columns && first <= rows &&
            count <= rows - first &&
            count <= std::numeric_limits<std::size_t>::max() / Width(type) /
                         columns &&
            (!count || data),
        "invalid mesh rows");
  if (memory < 0 || previous != count) {
    if (memory >= 0)
      Check(H5Sclose(std::exchange(memory, -1)) >= 0, "close mesh memory");
    memory = io::MemorySpace(count * columns);
    previous = count;
  }
  Check(memory >= 0 && io::SelectRows(space, first, count, columns),
        "select mesh rows");
  std::uint64_t dummy{};
  io::Selection view{dataset, Native::Type(type), memory, space, transfer};
  Check(view.Write(count ? data : &dummy), "write mesh rows");
}

void Dataset::Close() {
  if (!Active())
    return;
  bool ok = memory < 0 || H5Sclose(memory) >= 0;
  ok &= H5Sclose(space) >= 0;
  ok &= H5Dclose(dataset) >= 0;
  memory = space = dataset = transfer = -1;
  Check(ok, "close field dataset");
}

Dataset::~Dataset() {
  // Never close a parallel object implicitly on a rank-local exception.
  if (Active())
    Fail("field dataset left open", mpi::MyProc());
}

TileSelection::TileSelection(Dataset const& reference, amrex::Box const& bounds,
                             int width)
    : space(reference.space), region(bounds),
      dimensions{Dimension(bounds.length(2)), Dimension(bounds.length(1)),
                 Dimension(bounds.length(0)),
                 width == 1 ? 0 : Dimension(width)} {
  Check(reference.Active() && bounds.ok() && (width == 1 || width == 3) &&
            dimensions == reference.dimensions && H5Sselect_none(space) >= 0,
        "create volume selection");
}
void TileSelection::Add(amrex::Box const& tile) {
  Check(memory < 0 && tile.ok() && region.contains(tile),
        "invalid volume tile");
  auto const start = tile.smallEnd() - region.smallEnd();
  auto const size = tile.length();
  hsize_t const offset[] = {hsize_t(start[2]), hsize_t(start[1]),
                            hsize_t(start[0]), 0};
  hsize_t const length[] = {hsize_t(size[2]), hsize_t(size[1]),
                            hsize_t(size[0]), dimensions[3]};
  Check(H5Sselect_hyperslab(space, H5S_SELECT_OR, offset, nullptr, length,
                            nullptr) >= 0,
        "select volume tile");
}
void TileSelection::Finish(Dimension elements) {
  Check(memory < 0 && io::Selected(space, elements), "volume selection size");
  memory = io::MemorySpace(elements);
  Check(memory >= 0, "create volume memory");
}
void TileSelection::Write(Dataset const& target, void const* data) const {
  io::Selection view{target.dataset, Native::Type(target.type), memory, space,
                     target.transfer};
  Check(target.Active() && target.dimensions == dimensions && memory >= 0 &&
            data && view.Write(data),
        "write volume tile");
}
TileSelection::~TileSelection() {
  if (memory >= 0)
    Check(H5Sclose(memory) >= 0, "close volume selection");
}
} // namespace lbm3d::series
