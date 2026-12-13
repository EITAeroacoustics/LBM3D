#ifndef LBM3D_REFLECTED_TRANSPORT_DATA_H_
#define LBM3D_REFLECTED_TRANSPORT_DATA_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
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
  constexpr double thin_cell_relative_cap = 1.0e-1;
  constexpr double relative_roundoff_ulps = 262144.0;
  constexpr double cell_roundoff_ulps = 2048.0;
  // Volume sums have an absolute cell-scale roundoff floor. Its
  // relative effect reaches several percent only for vanishingly small cells;
  // the relative cap still rejects an entirely missing target row.
  double const tolerance =
      std::min(thin_cell_relative_cap * target_volume,
               std::max(relative_roundoff_ulps * epsilon * target_volume,
                        cell_roundoff_ulps * epsilon * cell_volume));
  return std::isfinite(incoming_volume) && std::isfinite(target_volume) &&
         target_volume > 0.0 &&
         std::abs(incoming_volume - target_volume) <= tolerance;
}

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
struct GradientNeighborData {
  CellIndex cell{};
  Point3 coefficient{};
};

struct GradientStencilData {
  CellIndex source_cell{};
  Point3 source_coefficient{};
  std::vector<GradientNeighborData> neighbors;
};

} // namespace lbm3d::case_io

#endif
