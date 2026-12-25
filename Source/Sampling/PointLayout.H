#ifndef LBM3D_POINT_LAYOUT_H_
#define LBM3D_POINT_LAYOUT_H_

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuAllocators.H>
#include <AMReX_PODVector.H>
#include <AMReX_REAL.H>

#include <array>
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
  using Allocator = amrex::PolymorphicArenaAllocator<amrex::Real>;
  static constexpr std::size_t target_bytes = 8u << 20;

  // Construct inside the active AMReX session, once per observer or final
  // output. Only the direct download buffer uses the pinned arena.
  PointBuffers();
  amrex::PODVector<amrex::Real, Allocator> local, received;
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
