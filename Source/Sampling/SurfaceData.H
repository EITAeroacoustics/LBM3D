#ifndef LBM3D_SURFACE_DATA_H_
#define LBM3D_SURFACE_DATA_H_
#include <algorithm>
#include <memory>
#include <limits>
#include <array>
#include <tuple>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>
namespace lbm3d::surface {
using Point = std::array<double, 3>;
using Values = std::array<double, 5>;
// Density, three velocity components and pressure fluctuation in FP64.
inline constexpr std::int64_t panel_bytes =
    std::tuple_size_v<Values> * sizeof(double);
static_assert(panel_bytes == 40);

// A batch may address eight supports with four scalars per panel. Preserve
// the archive's existing index domain even when transport uses smaller chunks.
inline constexpr std::int64_t max_surface_panels = INT_MAX / (8 * 4);
inline constexpr std::int64_t max_surface_nodes = INT_MAX / 3;
constexpr bool FitsSurface(std::int64_t panels, std::int64_t nodes) {
  return panels > 0 && panels <= max_surface_panels && nodes > 0 &&
         nodes <= max_surface_nodes;
}

// Signed file positions cover geometry once and all committed field rows.
// A wall-clock ceiling is not a reservation for every possible future step.
struct ArchiveSize {
  using Bytes = std::int64_t;
  Bytes geometry = 0, frame = 0;
  static constexpr Bytes limit = std::numeric_limits<Bytes>::max();
  constexpr bool Add(Bytes panels, Bytes nodes, bool polygons) {
    if (!FitsSurface(panels, nodes))
      return false;
    // FP64 xyz, connectivity, solid cell/subcell IDs, and static attributes.
    Bytes const mesh =
        24 * nodes + 64 * panels +
        (polygons ? 8 * (nodes + 2 * panels) + 32 * panels : 48 * panels);
    if (geometry > limit - mesh || frame > limit - panel_bytes * panels)
      return false;
    geometry += mesh;
    frame += panel_bytes * panels;
    return true;
  }
  // Lower bound for the MPIO image, including the three I64/FP64 time
  // axes. Metadata and filesystem allocation may require additional space.
  static constexpr Bytes header = 512;
  constexpr Bytes Minimum(Bytes frames, Bytes segments = 1) const {
    if (frames == 0)
      return 0;
    if (frames < 0 || frames > INT_MAX || segments < 1 || segments > frames ||
        frame == 0)
      return -1;
    auto axis = [](Bytes n) { return (n + 255) / 256 * 256 * 8; };
    auto const fixed = header + 2 * axis(frames) + axis(segments);
    if (geometry > limit - fixed || frames > (limit - fixed - geometry) / frame)
      return -1;
    return fixed + geometry + frames * frame;
  }
};

struct Panel {
  std::int64_t row;
  Point center, normal;
  double area;
  std::array<Point, 4> vertices;
  std::array<std::int64_t, 4> nodes{};
};

struct SamplingWindow {
  int interval = 1, begin = 1, end = INT_MAX;
  bool Valid() const { return interval > 0 && begin > 0 && end >= begin; }
  bool Due(int step) const {
    return step >= begin && step <= end && step % interval == 0;
  }
  std::int64_t Through(int step) const {
    return std::max(0, std::min(step, end) / interval - (begin - 1) / interval);
  }
  std::int64_t Step(std::int64_t row) const {
    return (row + 1 + (begin - 1) / interval) * interval;
  }
};

// Local geometry generation keeps a full global mesh off each rank.
struct PolygonRows {
  std::string body;
  std::int64_t first_node;
  std::vector<std::array<std::int64_t, 3>> cells;
  std::vector<std::uint64_t> subcells;
  std::vector<Point> points;
  std::vector<std::int64_t> connectivity;
};
struct Motion {
  std::string region = "fixed";
  Point origin{}, axis{1., 0., 0.};
  double omega = 0., initial = 0., reference = 0.;
  std::string Path() const { return "/Regions/" + region + "/Motion"; }
};
struct QuadSurface {
  std::string name;
  std::int64_t panels, nodes;
  Point lower, upper;
  std::array<int, 3> divisions;
  std::function<Point(std::int64_t)> node;
  std::function<Panel(std::int64_t)> panel;
  std::shared_ptr<PolygonRows const> polygons{};
  Motion motion{};
  // Resume authorization only. The P5 geometry and motion schema is unchanged.
  std::string region_binding;
};

// Owned by one observer. Serial wall samples reuse disjoint send/receive
// ranges of interleaved [rho,u,v,w]. Timings are local cumulative seconds.
struct WallTransfer {
  // Keep the CPU Arena behind the standard-only frame contract. Allocate
  // on the first remote transfer and retain the largest completed span.
  class Scratch {
    struct Storage;
    std::unique_ptr<Storage> storage;

  public:
    Scratch();
    ~Scratch();
    Scratch(Scratch&&) noexcept;
    Scratch& operator=(Scratch&&) noexcept;
    double* data() noexcept;
    std::size_t size() const noexcept;
    bool empty() const noexcept { return size() == 0; }
    void Grow(std::size_t count);
  } scratch;
  double packing = 0, exchange = 0;
};

// Borrowed until Frame returns. Empty owners participate with count zero.
struct RowView {
  std::string_view name;
  std::int64_t first;
  std::size_t count;
  Values const* data;
};
struct Receiver {
  virtual ~Receiver() = default;
  // Verify the authorized history before advancing. A dry run never stages
  // data.
  virtual void Prepare(bool check_only) = 0;
  virtual void Frame(int step, double time,
                     std::vector<RowView> const& surfaces) = 0;
  virtual void Flush(int step, bool final) = 0;
  // Fatal exit only: unlink owned private files without MPI or HDF5 calls.
  virtual void DiscardPending() noexcept {}
};
} // namespace lbm3d::surface
#endif
