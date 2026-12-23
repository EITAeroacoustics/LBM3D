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

struct DistributedPoints {
  std::vector<PointLocation> all;
  std::vector<OwnedPoint> local;
  // Root-only duplicate CSV rows and their first occurrence, until Bind.
  std::vector<std::array<int, 2>> aliases;
  std::vector<int> csv_rows;     // Root-only scatter order, consumed at Bind.
  std::vector<int> owner_counts; // Root only, from the original scatter.
};

// Collective preflight. All ranks use the same grid and group order.
// The returned plan owns its rows. The mask remains with the caller.
DistributedPoints ReadProbeGroup(std::string const& path,
                                 std::string const& name,
                                 std::vector<PointLevel> const& levels,
                                 OutputMask& mask);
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
std::vector<PointLevel> PointLevels(std::vector<LBM3D const*> const& levels);
} // namespace sample_point_detail
} // namespace lbm3d

#endif
