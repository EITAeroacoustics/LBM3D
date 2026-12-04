#ifndef LBM3D_REFLECTED_TRANSPORT_PACKAGE_H_
#define LBM3D_REFLECTED_TRANSPORT_PACKAGE_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace lbm3d::case_io {

using CellIndex = std::array<int, 3>;
using Point3 = std::array<double, 3>;

// All indices are global on this level. First moments are relative to the
// source cell's lower corner; volumes use this level's dimensionless units.
struct TransportMoment {
  double volume = 0.0;
  Point3 first_moment{};
};

// Both preprocessing and runtime check geometric row closure against the
// target's own fluid volume. Thin direct routes can lose absolute precision
// when subtracting nearly equal source and reflected volumes.
inline bool TargetRowVolumeCloses(double incoming_volume, double target_volume,
                                  double cell_volume) {
  if (target_volume == 0.0) {
    return incoming_volume == 0.0;
  }
  double const epsilon = std::numeric_limits<double>::epsilon();
  // Independent clipping has an absolute voxel-scale roundoff floor. Its
  // relative effect reaches several percent only for vanishingly small cells;
  // the relative cap still rejects an entirely missing target row.
  double const tolerance = std::min(1.0e-1 * target_volume,
                                    std::max(262144.0 * epsilon * target_volume,
                                             2048.0 * epsilon * cell_volume));
  return std::isfinite(incoming_volume) && std::isfinite(target_volume) &&
         target_volume > 0.0 &&
         std::abs(incoming_volume - target_volume) <= tolerance;
}

struct ReflectedRouteData {
  std::uint64_t triangle_id = 0;
  CellIndex surfel_cell{};
  CellIndex target_cell{};
  TransportMoment moment;
};

// Transient central Q=(xx,xy,xz,yy,yz,zz) for one incoming swept support.
// Its key includes source_cell and incoming_direction from the fragment.
struct ReflectedSupportData {
  std::uint64_t triangle_id = 0;
  CellIndex surfel_cell{};
  std::array<double, 6> central_second_moment{};
};

struct TransportTargetData {
  CellIndex target_cell{};
  int outgoing_direction = 0;
  TransportMoment moment;
};

struct TransportSourceData {
  CellIndex source_cell{};
  int incoming_direction = 0;
  TransportMoment fluid;
  TransportMoment hit;
  // Raw second moment of the hit volume about source_cell's lower corner.
  std::array<double, 6> hit_second_moment{};
  std::vector<TransportTargetData> targets;
};

// Direct and reflected targets are distinguished by outgoing_direction.
// The runtime maps (physical target cell, outgoing direction) to AA slots,
// then combines contributions from all source cells into a target-slot CSR.
// The hit moments independently give the fixed body's load and torque.
// V13 assembly must check every physical target/direction row across boxes:
// sum of incoming volumes equals that target's fluid volume for a uniform
// equilibrium population. This local box codec cannot check global closure.

// A Surfel-owning preprocessing box may contribute only part of a source/q.
// Fragments must be routed to the source-cell owner and merged before writing
// the source box; no fragment carries a local direct-flow remainder.
struct TransportSourceFragment {
  int producer_box_id = -1;
  CellIndex source_cell{};
  int incoming_direction = 0;
  CellIndex direct_target_cell{};
  TransportMoment fluid;
  std::vector<ReflectedRouteData> reflected;
  std::vector<ReflectedSupportData> supports;
};

struct GradientNeighborData {
  CellIndex cell{};
  Point3 coefficient{};
};

struct GradientStencilData {
  CellIndex source_cell{};
  Point3 source_coefficient{};
  std::vector<GradientNeighborData> neighbors;
};

struct ReflectedTransportBoxData {
  int level = 0;
  int box_id = 0;
  CellIndex box_lower{};
  CellIndex box_upper{};
  Point3 cell_size{};
  std::vector<TransportSourceData> sources;
  std::vector<GradientStencilData> gradients;
};

// The optional callback identifies valid direct targets with zero fluid volume;
// only bounded subtraction tails may be folded into a reflected route there.
std::vector<TransportSourceData> MergeTransportSourceFragments(
    std::vector<TransportSourceFragment> fragments, Point3 const& cell_size,
    std::function<bool(CellIndex const&)> const& zero_fluid_direct_target = {});

// One file per valid BoxArray box, including empty boxes. The preprocessing
// owner writes it; any solver rank can later read that box after remapping.
// The case package writes Complete only after all these files are complete.
// Before writing, the producer must use the same thin-cell fluid classifier
// for swept supports and fluid volumes; this codec cannot repair a mismatch.
void WriteReflectedTransportBox(std::string const& directory,
                                ReflectedTransportBoxData box);
ReflectedTransportBoxData
ReadReflectedTransportBox(std::string const& directory, int level, int box_id);

} // namespace lbm3d::case_io

#endif
