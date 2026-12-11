#include "ExtrudedCells.H"
#include "FirstHitSupport.H"
#include "NonconvexVoxelPartition.H"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <set>
#include <vector>

using lbm3d::preprocess::BuildLocalSurfels;
using lbm3d::preprocess::CellRegion;
using lbm3d::preprocess::FirstHitSupportMoment;
using lbm3d::preprocess::NonconvexVoxelPartition;
using lbm3d::preprocess::Point3;
using lbm3d::preprocess::SurfaceTriangle;
using lbm3d::preprocess::SurfelRecord;
using lbm3d::preprocess::Triangle;
using lbm3d::preprocess::VoxelBox;
using lbm3d::tests::Cell;
using lbm3d::tests::ExtrudedCells;
using lbm3d::tests::InsideExtrudedCells;

namespace {

std::vector<lbm3d::preprocess::ConvexPolyhedron>
FluidPieces(std::vector<Triangle> const& surface, VoxelBox const& voxel,
            std::set<Cell> const& solid_cells) {
  NonconvexVoxelPartition const partition(surface, voxel);
  std::vector<char> states;
  for (Point3 const& point : partition.QueryPoints()) {
    states.push_back(InsideExtrudedCells(point, solid_cells) ? 1 : 0);
  }
  return partition.FluidSubcells(states);
}

bool Near(double a, double b) { return std::abs(a - b) < 1.0e-10; }

} // namespace

int main() {
  std::set<Cell> const solid_cells{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
  auto const triangles = ExtrudedCells(solid_cells);
  std::vector<SurfaceTriangle> surface;
  for (Triangle const& triangle : triangles) {
    surface.push_back({surface.size(), triangle});
  }
  CellRegion const region{
      {0, 0, 0}, {2, 2, 0}, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}};
  auto const surfels = BuildLocalSurfels(surface, region);
  std::vector<SurfelRecord const*> nearby;
  std::vector<SurfelRecord const*> y_face;
  for (SurfelRecord const& surfel : surfels) {
    nearby.push_back(&surfel);
    if (surfel.cell == Cell{1, 1, 0} &&
        surfel.geometry.normal == Point3{0.0, 1.0, 0.0}) {
      y_face.push_back(&surfel);
    }
  }
  assert(y_face.size() == 2);
  Point3 const displacement{1.0, -1.0, 0.0};
  VoxelBox const solid_source{{0.0, 1.0, 0.0}, {1.0, 2.0, 1.0}};
  auto const solid_pieces = FluidPieces(triangles, solid_source, solid_cells);
  assert(solid_pieces.empty());
  VoxelBox const fluid_source{{1.0, 1.0, 0.0}, {2.0, 2.0, 1.0}};
  auto const fluid_pieces = FluidPieces(triangles, fluid_source, solid_cells);
  VoxelBox const cut_source{{0.5, 0.5, 0.0}, {1.5, 1.5, 1.0}};
  auto const cut_pieces = FluidPieces(triangles, cut_source, solid_cells);
  double solid_support = 0.0;
  double fluid_support = 0.0;
  double cut_support = 0.0;
  Point3 fluid_first{};
  for (SurfelRecord const* facet : y_face) {
    solid_support += FirstHitSupportMoment(*facet, nearby, displacement,
                                           solid_source, solid_pieces)
                         .volume;
    auto const first_pieces = lbm3d::preprocess::BuildFirstHitSupportPieces(
        *facet, nearby, displacement, fluid_source, fluid_pieces);
    auto const fluid_moment = FirstHitSupportMoment(
        *facet, nearby, displacement, fluid_source, fluid_pieces);
    auto const source_moments =
        lbm3d::preprocess::FirstHitSupportMoments(first_pieces, fluid_source);
    auto const routes = lbm3d::preprocess::BuildFirstHitTargetRoutes(
        first_pieces, *facet, {1, 1, 0}, {1, -1, 0}, {0.0, 0.0, 0.0},
        {1.0, 1.0, 1.0});
    double target_volume = 0.0;
    Point3 target_first{};
    for (auto const& route : routes) {
      target_volume += route.moments.volume;
      for (int axis = 0; axis < 3; ++axis) {
        target_first[axis] += route.moments.first_moment[axis];
      }
    }
    assert(Near(target_volume, source_moments.volume));
    for (int axis = 0; axis < 3; ++axis) {
      assert(Near(target_first[axis], source_moments.first_moment[axis]));
    }
    fluid_support += fluid_moment.volume;
    for (int axis = 0; axis < 3; ++axis) {
      fluid_first[axis] += fluid_moment.volume * fluid_moment.centroid[axis];
    }
    cut_support += FirstHitSupportMoment(*facet, nearby, displacement,
                                         cut_source, cut_pieces)
                       .volume;
  }
  assert(Near(solid_support, 0.0));
  assert(Near(fluid_support, 0.5));
  assert(Near(cut_support, 0.25));
  assert(Near(fluid_first[0] / fluid_support, 4.0 / 3.0));
  assert(Near(fluid_first[1] / fluid_support, 4.0 / 3.0));
  assert(Near(fluid_first[2] / fluid_support, 0.5));

  std::set<Cell> const u_cells{{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {0, 1, 0},
                               {2, 1, 0}, {0, 2, 0}, {2, 2, 0}};
  auto const u_triangles = ExtrudedCells(u_cells);
  std::vector<SurfaceTriangle> u_surface;
  for (Triangle const& triangle : u_triangles) {
    u_surface.push_back({u_surface.size(), triangle});
  }
  CellRegion const u_region{
      {0, 0, 0}, {0, 0, 0}, {-1.0, 1.0, -1.0}, {4.0, 4.0, 4.0}};
  auto const u_surfels = BuildLocalSurfels(u_surface, u_region);
  std::vector<SurfelRecord const*> u_nearby;
  std::vector<SurfelRecord const*> second_wall;
  for (SurfelRecord const& surfel : u_surfels) {
    u_nearby.push_back(&surfel);
    if (Near(surfel.geometry.centroid[0], 2.0) &&
        surfel.geometry.normal == Point3{-1.0, 0.0, 0.0}) {
      second_wall.push_back(&surfel);
    }
  }
  assert(second_wall.size() == 4);
  VoxelBox const wide_source{{-1.0, 1.0, -1.0}, {3.0, 5.0, 3.0}};
  auto const wide_fluid = FluidPieces(u_triangles, wide_source, u_cells);
  double raw_second_wall = 0.0;
  double first_hit_second_wall = 0.0;
  Point3 second_wall_first{};
  for (SurfelRecord const* facet : second_wall) {
    raw_second_wall += lbm3d::preprocess::SweptSurfelVoxelMoment(
                           facet->geometry, {-4.0, 0.0, 0.0}, wide_source)
                           .volume;
    auto const corrected = FirstHitSupportMoment(
        *facet, u_nearby, {4.0, 0.0, 0.0}, wide_source, wide_fluid);
    first_hit_second_wall += corrected.volume;
    for (int axis = 0; axis < 3; ++axis) {
      second_wall_first[axis] += corrected.volume * corrected.centroid[axis];
    }
  }
  assert(Near(raw_second_wall, 6.0));
  assert(Near(first_hit_second_wall, 2.0));
  assert(Near(second_wall_first[0] / first_hit_second_wall, 1.5));
  assert(Near(second_wall_first[1] / first_hit_second_wall, 2.0));
  assert(Near(second_wall_first[2] / first_hit_second_wall, 0.5));
  VoxelBox const reflected_wide_target{{-5.0, 1.0, -1.0}, {-1.0, 5.0, 3.0}};
  double reflected_second_wall = 0.0;
  double second_wall_xx = 0.0;
  double second_wall_yy = 0.0;
  double second_wall_zz = 0.0;
  for (SurfelRecord const* facet : second_wall) {
    auto const pieces = lbm3d::preprocess::BuildFirstHitSupportPieces(
        *facet, u_nearby, {4.0, 0.0, 0.0}, wide_source, wide_fluid);
    auto const source_moments =
        lbm3d::preprocess::FirstHitSupportMoments(pieces, wide_source);
    auto const centroid_x =
        wide_source.lower[0] +
        source_moments.first_moment[0] / source_moments.volume;
    auto const centroid_y =
        wide_source.lower[1] +
        source_moments.first_moment[1] / source_moments.volume;
    auto const centroid_z =
        wide_source.lower[2] +
        source_moments.first_moment[2] / source_moments.volume;
    second_wall_xx +=
        source_moments.central_second_moment.xx +
        source_moments.volume * (centroid_x - 1.5) * (centroid_x - 1.5);
    second_wall_yy +=
        source_moments.central_second_moment.yy +
        source_moments.volume * (centroid_y - 2.0) * (centroid_y - 2.0);
    second_wall_zz +=
        source_moments.central_second_moment.zz +
        source_moments.volume * (centroid_z - 0.5) * (centroid_z - 0.5);
    reflected_second_wall +=
        lbm3d::preprocess::FirstHitReflectedTargetMoment(
            pieces, *facet, {4.0, 0.0, 0.0}, wide_source, reflected_wide_target)
            .volume;
  }
  assert(Near(reflected_second_wall, first_hit_second_wall));
  assert(Near(second_wall_xx, 1.0 / 6.0));
  assert(Near(second_wall_yy, 2.0 / 3.0));
  assert(Near(second_wall_zz, 1.0 / 6.0));
  std::reverse(u_nearby.begin(), u_nearby.end());
  double reordered_second_wall = 0.0;
  for (SurfelRecord const* facet : second_wall) {
    reordered_second_wall +=
        FirstHitSupportMoment(*facet, u_nearby, {4.0, 0.0, 0.0}, wide_source,
                              wide_fluid)
            .volume;
  }
  assert(reordered_second_wall == first_hit_second_wall);

  VoxelBox const unit_source{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}};
  auto const unit_fluid = FluidPieces({}, unit_source, {});
  SurfelRecord const x_wall{
      100,
      {0, 0, 0},
      {{{1.0, 0.0, 0.0}, {1.0, 0.0, 1.0}, {1.0, 2.0, 1.0}, {1.0, 2.0, 0.0}},
       {1.0, 1.0, 0.5},
       {-1.0, 0.0, 0.0},
       2.0}};
  SurfelRecord const y_wall{
      101,
      {0, 0, 0},
      {{{0.0, 1.0, 0.0}, {2.0, 1.0, 0.0}, {2.0, 1.0, 1.0}, {0.0, 1.0, 1.0}},
       {1.0, 1.0, 0.5},
       {0.0, -1.0, 0.0},
       2.0}};
  std::vector<SurfelRecord const*> const crossing_walls{&x_wall, &y_wall};
  auto const x_first = FirstHitSupportMoment(
      x_wall, crossing_walls, {1.0, 1.0, 0.0}, unit_source, unit_fluid);
  auto const y_first = FirstHitSupportMoment(
      y_wall, crossing_walls, {1.0, 1.0, 0.0}, unit_source, unit_fluid);
  assert(Near(x_first.volume, 0.5));
  assert(Near(y_first.volume, 0.5));
  assert(Near(x_first.centroid[0], 2.0 / 3.0));
  assert(Near(x_first.centroid[1], 1.0 / 3.0));
  assert(Near(y_first.centroid[0], 1.0 / 3.0));
  assert(Near(y_first.centroid[1], 2.0 / 3.0));

  auto const x_pieces = lbm3d::preprocess::BuildFirstHitSupportPieces(
      x_wall, crossing_walls, {1.0, 1.0, 0.0}, unit_source, unit_fluid);
  auto const x_moments =
      lbm3d::preprocess::FirstHitSupportMoments(x_pieces, unit_source);
  assert(Near(x_moments.central_second_moment.xx, 1.0 / 36.0));
  assert(Near(x_moments.central_second_moment.xy, 1.0 / 72.0));
  assert(Near(x_moments.central_second_moment.yy, 1.0 / 36.0));
  assert(Near(x_moments.central_second_moment.zz, 1.0 / 24.0));
  VoxelBox const target_y_min{{0.0, -1.0, 0.0}, {1.0, 0.0, 1.0}};
  VoxelBox const target_y_max{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}};
  auto const target_min = lbm3d::preprocess::FirstHitReflectedTargetMoment(
      x_pieces, x_wall, {1.0, 1.0, 0.0}, unit_source, target_y_min);
  auto const target_max = lbm3d::preprocess::FirstHitReflectedTargetMoment(
      x_pieces, x_wall, {1.0, 1.0, 0.0}, unit_source, target_y_max);
  auto const target_min_moments =
      lbm3d::preprocess::FirstHitReflectedTargetMoments(
          x_pieces, x_wall, {1.0, 1.0, 0.0}, unit_source, target_y_min);
  auto const target_max_moments =
      lbm3d::preprocess::FirstHitReflectedTargetMoments(
          x_pieces, x_wall, {1.0, 1.0, 0.0}, unit_source, target_y_max);
  assert(Near(target_min.volume + target_max.volume, x_first.volume));
  for (int axis = 0; axis < 3; ++axis) {
    double const first = target_min.volume * target_min.centroid[axis] +
                         target_max.volume * target_max.centroid[axis];
    assert(Near(first, x_first.volume * x_first.centroid[axis]));
  }
  auto const merged_second =
      [&](int first_axis, int second_axis,
          double lbm3d::preprocess::SymmetricSecondMoment::* entry) {
        double value = 0.0;
        for (auto const& moment : {target_min_moments, target_max_moments}) {
          double const first_delta =
              moment.first_moment[first_axis] / moment.volume -
              x_moments.first_moment[first_axis] / x_moments.volume;
          double const second_delta =
              moment.first_moment[second_axis] / moment.volume -
              x_moments.first_moment[second_axis] / x_moments.volume;
          value += moment.central_second_moment.*entry +
                   moment.volume * first_delta * second_delta;
        }
        return value;
      };
  using lbm3d::preprocess::SymmetricSecondMoment;
  assert(Near(merged_second(0, 0, &SymmetricSecondMoment::xx),
              x_moments.central_second_moment.xx));
  assert(Near(merged_second(0, 1, &SymmetricSecondMoment::xy),
              x_moments.central_second_moment.xy));
  assert(Near(merged_second(0, 2, &SymmetricSecondMoment::xz),
              x_moments.central_second_moment.xz));
  assert(Near(merged_second(1, 1, &SymmetricSecondMoment::yy),
              x_moments.central_second_moment.yy));
  assert(Near(merged_second(1, 2, &SymmetricSecondMoment::yz),
              x_moments.central_second_moment.yz));
  assert(Near(merged_second(2, 2, &SymmetricSecondMoment::zz),
              x_moments.central_second_moment.zz));

  auto const routes = lbm3d::preprocess::BuildFirstHitTargetRoutes(
      x_pieces, x_wall, {0, 0, 0}, {1, 1, 0}, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0});
  assert(routes.size() == 2);
  double routed_volume = 0.0;
  Point3 routed_first{};
  for (auto const& route : routes) {
    routed_volume += route.moments.volume;
    for (int axis = 0; axis < 3; ++axis) {
      routed_first[axis] += route.moments.first_moment[axis];
    }
  }
  assert(Near(routed_volume, x_moments.volume));
  for (int axis = 0; axis < 3; ++axis) {
    assert(Near(routed_first[axis], x_moments.first_moment[axis]));
  }

  SurfelRecord shifted_x = x_wall;
  SurfelRecord shifted_y = y_wall;
  double constexpr fine_width = 0.0625;
  for (SurfelRecord* facet : {&shifted_x, &shifted_y}) {
    for (Point3& vertex : facet->geometry.vertices) {
      for (double& coordinate : vertex) {
        coordinate = 90.0 + fine_width * coordinate;
      }
    }
    for (double& coordinate : facet->geometry.centroid) {
      coordinate = 90.0 + fine_width * coordinate;
    }
    facet->geometry.area *= fine_width * fine_width;
  }
  VoxelBox const shifted_source{
      {90.0, 90.0, 90.0},
      {90.0 + fine_width, 90.0 + fine_width, 90.0 + fine_width}};
  auto const shifted_fluid = FluidPieces({}, shifted_source, {});
  std::vector<SurfelRecord const*> const shifted_walls{&shifted_x, &shifted_y};
  auto const shifted_first = FirstHitSupportMoment(
      shifted_x, shifted_walls, {fine_width, fine_width, 0.0}, shifted_source,
      shifted_fluid);
  auto const shifted_pieces = lbm3d::preprocess::BuildFirstHitSupportPieces(
      shifted_x, shifted_walls, {fine_width, fine_width, 0.0}, shifted_source,
      shifted_fluid);
  auto const shifted_moments =
      lbm3d::preprocess::FirstHitSupportMoments(shifted_pieces, shifted_source);
  assert(Near(shifted_first.volume,
              x_first.volume * fine_width * fine_width * fine_width));
  assert(
      Near(shifted_first.centroid[0], 90.0 + fine_width * x_first.centroid[0]));
  assert(
      Near(shifted_first.centroid[1], 90.0 + fine_width * x_first.centroid[1]));
  double const expected_xx =
      x_moments.central_second_moment.xx * std::pow(fine_width, 5);
  double const expected_xy =
      x_moments.central_second_moment.xy * std::pow(fine_width, 5);
  assert(std::abs(shifted_moments.central_second_moment.xx - expected_xx) <
         expected_xx * 1.0e-9);
  assert(std::abs(shifted_moments.central_second_moment.xy - expected_xy) <
         expected_xy * 1.0e-9);
}
