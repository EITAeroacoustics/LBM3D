#ifndef LBM3D_SAMPLE_POINT_PLAN_H_
#define LBM3D_SAMPLE_POINT_PLAN_H_

#include "PointLayout.H"
#include "SampleStorage.H"
#include <GridQuery.H>

#include <AMReX_GpuContainers.H>

#include <cmath>
#include <cstddef>
#include <fstream>
#include <string>
#include <vector>

namespace lbm3d {
class LBM3D;
class OutputMask;

namespace sample_point_detail {

// Borrow a fixed hierarchy for one probe batch or integration surface.
class PointLookup {
  std::vector<PointLevel> const& levels;
  std::vector<grid::CellLookup> cells;
  // One temporary stencil footprint per level. A finer-level miss is
  // conclusive only inside the exact region queried on that level.
  struct Footprint {
    amrex::Box region;
    grid::Hits hits;
  };
  std::vector<Footprint> footprints;
  // Centers can borrow a previous support query, but only stencils
  // populate the footprint. Keep the single-cell fallback otherwise.
  int FindSupport(int level, amrex::IntVect const& cell,
                  PointLocation const* center = nullptr,
                  amrex::Box const* stencil = nullptr);

public:
  explicit PointLookup(std::vector<PointLevel> const& levels);
  enum class Bounds { Probe, Surface };
  PointLocation Locate(std::array<amrex::Real, 3> const& point, Bounds bounds,
                       PointLocation const* hint = nullptr,
                       amrex::Box const* stencil = nullptr);
  // Check finer levels even when the parent box is known. Integer and
  // reconstructed cell-center positions may round to different cells.
  int SupportBox(PointLocation const& center, amrex::IntVect const& iv,
                 std::array<double, 3> const& y, amrex::Box const& stencil) {
    auto const hit = Locate(y, Bounds::Surface, &center, &stencil);
    if (hit.level != center.level)
      return -1;
    return amrex::IntVect(hit.cell) == iv ? hit.box
                                          : FindSupport(center.level, iv);
  }
};

// Placement hints and sampling must select the same eight cell centers.
amrex::Box CellSupport(amrex::Geometry const& g, std::array<double, 3> const& x,
                       std::array<double, 8>* weights = nullptr);

inline std::array<double, 3> CellPosition(amrex::Geometry const& g,
                                          amrex::IntVect const& iv) {
  std::array<double, 3> y;
  for (int a = 0; a < 3; ++a)
    y[a] = g.CellCenter(iv[a] - g.Domain().smallEnd(a), a);
  return y;
}

// Accumulate in the same order on the source rank and on the writer.
// Probe plans mark omitted zero-weight corners with a negative slot.
template <class Read>
inline std::array<double, 4> Interpolate(LinearStencil const& stencil,
                                         int fields, Read read) {
  std::array<double, 4> result{};
  for (int k = 0; k < 8; ++k) {
    if (stencil.slots[k] < 0)
      continue;
    auto const* src = read(stencil.slots[k]);
    for (int c = 0; c < fields; ++c) {
#if defined(__FMA__) && !defined(AMREX_USE_GPU)
      // Local and remote rows must round identically even when only one
      // of the two call sites is vectorized.
      result[c] = std::fma(stencil.weights[k], src[c], result[c]);
#else
      result[c] += stencil.weights[k] * src[c];
#endif
    }
  }
  return result;
}

// Linear offsets in a virtual (i,j,k,local FAB) box, never a dense field.
struct BoxBatch {
  int first = 0;
  int count = 0;
  amrex::BoxIndexerND<4> indexer;
};

// One writable slot, independently packed in each group's field order.
struct PointTarget {
  amrex::Real* values;
  int count;
  amrex::GpuArray<int, 4> fields;

  AMREX_GPU_DEVICE AMREX_FORCE_INLINE void
  Store(int position, amrex::Real const* moments) const noexcept {
    for (int component = 0; component < count; ++component)
      values[position * count + component] = moments[fields[component]];
  }
};

// One fixed AMReX partition owns the offsets and their matching indexers.
// The caller owns the output slots and fences reads before advancing AA.
class PointReadLayout {
public:
  PointReadLayout() = default;
  PointReadLayout(PointReadLayout const&) = delete;
  PointReadLayout& operator=(PointReadLayout const&) = delete;

  void Bind(std::vector<LBM3D const*> const& levels,
            std::vector<OwnedPoint> owned);
  int LocalCount() const { return static_cast<int>(m_cells.size()); }
  std::size_t LevelCount() const { return m_batches.size(); }
  void Launch(std::size_t level, LBM3D const& solver, PointTarget first,
              PointTarget second = {}) const;
  void AddStorage(SampleStorage& bytes) const {
    bytes.device += CapacityBytes(m_cells);
    bytes.host += CapacityBytes(m_batches);
    for (auto const& level : m_batches)
      bytes.host += CapacityBytes(level);
  }

private:
  std::vector<std::vector<BoxBatch>> m_batches;
  amrex::Gpu::DeviceVector<amrex::Long> m_cells;
};

constexpr std::size_t sample_points_per_batch = PointBuffers::max_points;

class PointCsvReader {
public:
  explicit PointCsvReader(
      std::string const& path,
      std::string parameter_name = "lbm3d.sample_points_input");

  bool Next(PointLocation& point);

  std::size_t LineNumber() const { return m_line_number; }

private:
  std::ifstream m_input;
  std::string m_path;
  std::string m_line;
  std::size_t m_line_number = 1;
  std::size_t m_point_count = 0;
};

std::vector<PointLocation> ReadPointBatch(PointCsvReader& reader);
enum class PointMode { Cell, Linear, CheckLinear };
DistributedPoints DistributePoints(std::vector<PointLocation> root_points,
                                   std::vector<PointLevel> const& levels,
                                   OutputMask& mask, std::string const& label,
                                   std::size_t point_offset, PointMode mode,
                                   PointLocations located = {});

} // namespace sample_point_detail
} // namespace lbm3d

#endif
