#ifndef LBM3D_POINT_LAYOUT_H_
#define LBM3D_POINT_LAYOUT_H_

#include <AMReX_Array.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include "SampleStorage.H"
#include <AMReX_REAL.H>

#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace lbm3d {
class LBM3D;

class OutputMask;

// Lightweight AMReX handles are available before GPU state allocation.
struct PointLevel {
  amrex::Geometry geometry;
  amrex::BoxArray boxes;
  amrex::DistributionMapping mapping;
};

struct PointLocation {
  std::array<amrex::Real, 3> requested;
  std::array<int, 3> cell{};
  int level = -1;
  int box = -1;
};

struct OwnedPoint {
  std::array<int, 3> cell;
  int level;
  int box;
  int position;
};

// Slots refer to the caller's compact value layout in AMReX box order.
struct LinearStencil {
  std::array<int, 8> slots;
  std::array<double, 8> weights;
};

// A surface owns the device values. Publish only after the level read
// completes. Slots are consumed once, when the point plan binds.
struct PointFrame {
  std::vector<int> slots;
  LBM3D const* owner = nullptr;
  amrex::Real const* values = nullptr;
  int level = -1;
  int step = -1;
};

// Both modes borrow the same immutable, already located CSV on the root.
using PointLocations = std::shared_ptr<std::vector<PointLocation> const>;

struct DistributedPoints {
  std::shared_ptr<PointFrame> frame;
  PointLocations all;
  std::vector<OwnedPoint> local;
  std::vector<LinearStencil> stencils; // Root only, linear mode.
  // Root maps each CSV row (cell) or support (linear) to a gathered sample.
  struct Row {
    int owner = -1;
    int local = 0;
  };
  std::vector<Row> rows;
  std::vector<int> owner_counts; // Root only, from the original scatter.
  // Root broadcasts the global shape before planning any online batches.
  bool probe_linear = false;
  std::array<int, 2> probe_shape{}; // row count, unique support count
  std::size_t SupportCount() const {
    return std::accumulate(owner_counts.begin(), owner_counts.end(),
                           std::size_t(0));
  }
};

// Collective preflight. All ranks use the same grid and group order.
// The returned plan owns its rows. The mask remains with the caller.
DistributedPoints ReadProbeGroup(std::string const& path,
                                 std::string const& name,
                                 std::vector<PointLevel> const& levels,
                                 OutputMask& mask, bool linear = true,
                                 PointLocations located = {});
// Host storage shared by sequential drains of one observer, never across
// observers. Only the root needs the receive buffer in a multi-rank run.
struct PointBuffers {
  static constexpr std::size_t target_bytes = 8u << 20;
  static constexpr std::size_t max_points = 65536;
  static constexpr std::size_t max_supports = max_points * 8;
  static constexpr int max_steps = 64;
  static_assert(max_supports * 4 * max_steps <=
                std::numeric_limits<int>::max());

  // One slot is indivisible. Linear mode may need eight distinct supports
  // per point. The 8 MiB target limits temporal batching, not a single frame.
  static int Steps(std::size_t rows, int fields) {
    AMREX_ALWAYS_ASSERT(rows > 0);
    auto const bytes = Elements(rows, 1, fields) * sizeof(amrex::Real);
    return std::clamp(int(target_bytes / bytes), 1, max_steps);
  }
  static std::size_t Elements(std::size_t supports, int steps, int fields) {
    AMREX_ALWAYS_ASSERT(supports <= max_supports && steps >= 1 &&
                        steps <= max_steps && fields >= 1 && fields <= 4);
    return supports * steps * fields;
  }

  // Construct inside the active AMReX session, once per observer or final
  // output. Only the direct download buffer uses the pinned arena.
  PointBuffers();
  SampleHostBuffer<amrex::Real> local, received;
};

// One descriptor per CSV. Consecutive compatible outputs share a single
// device allocation owned by their first descriptor, including on empty ranks.
struct ProbeBatch {
  struct SampleEvent {
    int coarse_step;
    double time;
  };

  std::size_t input, output_count = 1;
  // Keep the original batch and flush cadence even for short runs.
  int interval_steps, buffer_steps, reserved_steps;
  int field_count, column_count;
  std::array<int, 4> columns{0, 1, 2, 3};
  amrex::GpuArray<int, 4> field_indices{};

  ProbeBatch(std::size_t input_index, int interval, int points,
             std::vector<std::string> const& fields);
  bool Include(ProbeBatch& other);
  std::size_t Elements(std::size_t count) const {
    return reserved_steps
               ? PointBuffers::Elements(count, reserved_steps, field_count)
               : 0;
  }
};

namespace sample_point_detail {
inline bool ContainsCoordinate(amrex::Geometry const& geometry, int axis,
                               amrex::Real position) {
  return position >= geometry.ProbLo(axis) && position < geometry.ProbHi(axis);
}

// After the physical domain check, use the nearest AMReX face to decide
// which half-open cell owns the point. The offset can round across a face.
inline int ContainingCell(amrex::Geometry const& geometry, int axis,
                          amrex::Real position) {
  auto const& domain = geometry.Domain();
  auto const offset =
      (position - geometry.ProbLo(axis)) / geometry.CellSize(axis);
  if (offset >= domain.length(axis) - 0.5)
    return domain.bigEnd(axis);
  int const face = static_cast<int>(offset + 0.5);
  int const right = domain.smallEnd(axis) + face;
  return position < geometry.LoEdge(face, axis) ? right - 1 : right;
}

struct PointPlan;
std::vector<PointLevel> PointLevels(std::vector<LBM3D const*> const& levels);
} // namespace sample_point_detail
} // namespace lbm3d

#endif
