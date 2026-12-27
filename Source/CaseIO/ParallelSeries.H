#ifndef LBM3D_PARALLEL_SERIES_H_
#define LBM3D_PARALLEL_SERIES_H_

#include "ArchiveDriver.H"
#include <AMReX_Box.H>
#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <type_traits>
#include <utility>

namespace lbm3d::series {
using Dimension = std::uint64_t;
enum class Scalar { Float64, Int32, UInt8, Int64, UInt64 };
constexpr std::size_t Width(Scalar type) {
  return type == Scalar::UInt8 ? 1 : type == Scalar::Int32 ? 4 : 8;
}
template <class T> constexpr Scalar Kind() {
  if constexpr (std::is_same_v<T, double>)
    return Scalar::Float64;
  else if constexpr (std::is_same_v<T, std::int32_t>)
    return Scalar::Int32;
  else if constexpr (std::is_same_v<T, std::uint64_t>)
    return Scalar::UInt64;
  else {
    static_assert(std::is_same_v<T, std::int64_t>);
    return Scalar::Int64;
  }
}

// Cleanup may unlink a private staging file but cannot enter MPI.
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
[[noreturn]] void Fail(std::string const& context, int rank);
void Check(bool ok, std::string const& context);
void Agree(bool ok, std::string const& context);

// File roots are borrowed. OpenGroup returns one group to close once, after
// its last use. A copied location never extends the lifetime of either.
class Location {
  friend struct Native;
  std::int64_t id = -1;
};
Location OpenGroup(Location root, std::string const& key, bool create = false);
[[nodiscard]] bool CloseGroup(Location group);
void EndGroup(Location group);
void Group(Location root, std::string const& key);
void CheckLinks(Location root, std::string const& key);
Dimension LinkCount(Location root, std::string const& key);
void LinkObject(Location from, std::string const& key, Location to,
                std::string const& link);
bool SameObject(Location from, std::string const& key, Location to,
                std::string const& link);
bool HasAttribute(Location object, std::string const& key);

using TripleValue = std::array<double, 3>;
void Text(Location object, std::string const& key, std::string const& value);
void WriteTriple(Location object, std::string const& key,
                 TripleValue const& value);
namespace detail {
[[nodiscard]] bool Put(Location object, std::string const& key, Scalar kind,
                       void const* value, bool update);
void Read(Location object, std::string const& key, Scalar kind, void* value);
std::string ReadText(Location object, std::string const& key);
TripleValue ReadTriple(Location object, std::string const& key);
} // namespace detail
template <class T>
[[nodiscard]] bool WriteScalar(Location object, std::string const& key, T value,
                               bool update = false) {
  return detail::Put(object, key, Kind<T>(), &value, update);
}
template <class T> T Get(Location object, std::string const& key) {
  if constexpr (std::is_same_v<T, std::string>)
    return detail::ReadText(object, key);
  else if constexpr (std::is_same_v<T, TripleValue>)
    return detail::ReadTriple(object, key);
  else {
    T value{};
    detail::Read(object, key, Kind<T>(), &value);
    return value;
  }
}

// Local metadata operations use SELF. A new staging file must be claimed
// between successful creation and validating the storage marker.
class LocalFile {
  std::string path;
  std::int64_t file;
  bool creating, properties_closed;

public:
  LocalFile(std::string const& name, bool read, case_io::Driver driver);
  LocalFile(LocalFile const&) = delete;
  LocalFile& operator=(LocalFile const&) = delete;
  bool Active() const { return file >= 0; }
  Location Identify() const;
  void Close();
};

// Parallel files close only at a common boundary, never on stack unwinding.
class File {
  friend class Dataset;
  std::int64_t file = -1, transfer = -1;
  std::string path;
  bool writable = false;
  enum class Mode { Create, Append, Read };
  enum class Operation { Read, Create, StartAxis, AppendAxis, ReadAxis };
  void Open(std::string const& name, Mode mode, case_io::Driver driver);
  void CloseChecked();
  void Axis(std::string const& key, Dimension i, Dimension n, Scalar type,
            void* data, bool read) const;

public:
  File() = default;
  File(File const&) = delete;
  File& operator=(File const&) = delete;
  void Create(std::string const& name) {
    Open(name, Mode::Create, case_io::OutputDriver());
  }
  void Append(std::string const& name,
              case_io::Driver driver = case_io::OutputDriver()) {
    Open(name, Mode::Append, driver);
  }
  void Read(std::string const& name, case_io::Driver driver) {
    Open(name, Mode::Read, driver);
  }
  bool Active() const { return file >= 0; }
  Location Root() const;
  void End();
  void Flush() const;
  // The caller already flushed the committed prefix.
  void CloseFlushed() { CloseChecked(); }
  // Scientific frames rely on the collective close for their final flush.
  void EndFrame() { CloseChecked(); }
  enum class Coverage { Partial, Complete };
  template <class T>
  void Rows(std::string const& key, Dimension total, Dimension first,
            Dimension count, Dimension width, T* data, bool read,
            Coverage coverage = Coverage::Partial) const {
    TransferRows(key, total, first, count, width, Kind<T>(), data,
                 read ? Operation::Read : Operation::Create, coverage);
  }
  template <class T>
  void ReadAxisBlock(std::string const& key, Dimension i, Dimension n,
                     T* data) const {
    Axis(key, i, n, Kind<T>(), data, true);
  }
  template <class T>
  void WriteAxisBlock(std::string const& key, Dimension i, Dimension n,
                      T* data) const {
    Axis(key, i, n, Kind<T>(), data, false);
  }
  template <class T>
  void WriteAxis(std::string const& key, Dimension i, T value) const {
    WriteAxisBlock(key, i, 1, &value);
  }

private:
  void TransferRows(std::string const& key, Dimension total, Dimension first,
                    Dimension count, Dimension width, Scalar type, void* data,
                    Operation operation, Coverage coverage) const;
};

// A fixed dataset borrows the open file's transfer policy. Row writes may
// reuse the memory shape. No per-tile or per-row collective coordination.
class Dataset {
  friend class TileSelection;
  std::int64_t dataset = -1, space = -1, transfer = -1, memory = -1;
  Scalar type{};
  std::array<Dimension, 4> dimensions{};
  Dimension previous = 0;

public:
  Dataset() = default;
  Dataset(Dataset const&) = delete;
  Dataset& operator=(Dataset const&) = delete;
  ~Dataset();
  bool Active() const { return dataset >= 0; }
  void Create(File const& owner, Location group, char const* name, Scalar kind,
              std::span<Dimension const> shape);
  void WriteRows(Dimension first, Dimension count, void const* data);
  void Close();
};

// The selection borrows its reference dataset's space. Its file positions
// may be reused for fields with the same shape and different scalar types.
class TileSelection {
  std::int64_t space, memory = -1;
  amrex::Box region;
  std::array<Dimension, 4> dimensions;

public:
  TileSelection(Dataset const& reference, amrex::Box const& bounds, int width);
  TileSelection(TileSelection const&) = delete;
  TileSelection& operator=(TileSelection const&) = delete;
  ~TileSelection();
  void Add(amrex::Box const& tile);
  void Finish(Dimension elements);
  void Write(Dataset const& target, void const* data) const;
};
} // namespace lbm3d::series
#endif
