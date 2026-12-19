#ifndef LBM3D_POINT_LAYOUT_H_
#define LBM3D_POINT_LAYOUT_H_

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_REAL.H>

#include <array>
#include <vector>

namespace lbm3d {
class LBM3D;

namespace sample_point_detail {

// Lightweight AMReX handles are available before GPU state allocation.
struct PointLevel {
  amrex::Geometry geometry;
  amrex::BoxArray boxes;
  amrex::DistributionMapping mapping;
};
std::vector<PointLevel> PointLevels(std::vector<LBM3D const*> const& levels);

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
  std::vector<int> owner_counts; // Root only, from the original scatter.
};

} // namespace sample_point_detail
} // namespace lbm3d

#endif
