#include "ExtrudedCells.H"
#include "NonconvexVoxelPartition.H"

#include <cassert>
#include <cmath>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using lbm3d::preprocess::NonconvexVoxelPartition;
using lbm3d::preprocess::Point3;
using lbm3d::preprocess::Triangle;
using lbm3d::preprocess::VoxelBox;
using lbm3d::tests::Cell;
using lbm3d::tests::ExtrudedCells;
using lbm3d::tests::InsideExtrudedCells;

namespace {

bool Near(double actual, double expected) {
  return std::abs(actual - expected) < 1.0e-10;
}

std::vector<Triangle> BoxSurface(Point3 const& lo, Point3 const& hi) {
  Point3 const p000{lo[0], lo[1], lo[2]};
  Point3 const p001{lo[0], lo[1], hi[2]};
  Point3 const p010{lo[0], hi[1], lo[2]};
  Point3 const p011{lo[0], hi[1], hi[2]};
  Point3 const p100{hi[0], lo[1], lo[2]};
  Point3 const p101{hi[0], lo[1], hi[2]};
  Point3 const p110{hi[0], hi[1], lo[2]};
  Point3 const p111{hi[0], hi[1], hi[2]};
  return {{{p000, p001, p011}}, {{p000, p011, p010}}, {{p100, p110, p111}},
          {{p100, p111, p101}}, {{p000, p100, p101}}, {{p000, p101, p001}},
          {{p010, p011, p111}}, {{p010, p111, p110}}, {{p000, p010, p110}},
          {{p000, p110, p100}}, {{p001, p101, p111}}, {{p001, p111, p011}}};
}

template <typename Inside>
auto Evaluate(NonconvexVoxelPartition const& partition, Inside&& inside) {
  auto const points = partition.QueryPoints();
  std::vector<char> states;
  states.reserve(points.size());
  for (Point3 const& point : points) {
    states.push_back(inside(point) ? 1 : 0);
  }
  return partition.Evaluate(states);
}

} // namespace

int main() {
  std::set<Cell> const l_cells{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
  auto const l_surface = ExtrudedCells(l_cells);
  VoxelBox const l_voxel{{0.5, 0.5, 0.0}, {1.5, 1.5, 1.0}};
  NonconvexVoxelPartition const l_partition(l_surface, l_voxel);
  auto const l_result = Evaluate(l_partition, [&](Point3 const& point) {
    return InsideExtrudedCells(point, l_cells);
  });
  assert(Near(l_result.solid.volume, 0.75));
  assert(Near(l_result.fluid.volume, 0.25));
  assert(Near(l_result.solid.centroid[0], 11.0 / 12.0));
  assert(Near(l_result.fluid.centroid[0], 1.25));
  std::vector<char> l_states;
  for (Point3 const& point : l_partition.QueryPoints()) {
    l_states.push_back(InsideExtrudedCells(point, l_cells) ? 1 : 0);
  }
  double piece_volume = 0.0;
  double clipped_piece_volume = 0.0;
  Point3 piece_first{};
  for (auto const& piece : l_partition.FluidSubcells(l_states)) {
    auto const moment = lbm3d::preprocess::ConvexPolyhedronMoment(piece);
    piece_volume += moment.volume;
    clipped_piece_volume +=
        lbm3d::preprocess::ConvexPolyhedronMoment(
            lbm3d::preprocess::ClipConvexPolyhedron(
                piece, {1.0, 0.0, 0.0}, 1.25,
                lbm3d::preprocess::SurfelTolerances{}.clipping_fraction))
            .volume;
    for (int axis = 0; axis < 3; ++axis) {
      piece_first[axis] += moment.volume * moment.centroid[axis];
    }
  }
  assert(Near(piece_volume, l_result.fluid.volume));
  assert(Near(clipped_piece_volume, 0.125));
  for (int axis = 0; axis < 3; ++axis) {
    assert(Near(piece_first[axis],
                l_result.fluid.volume * l_result.fluid.centroid[axis]));
  }
  double partition_volume = 0.0;
  Point3 first_moment{};
  for (int i = -1; i < 3; ++i) {
    for (int j = -1; j < 3; ++j) {
      VoxelBox const voxel{{i + 0.5, j + 0.5, 0.0}, {i + 1.5, j + 1.5, 1.0}};
      NonconvexVoxelPartition const partition(l_surface, voxel);
      auto const result = Evaluate(partition, [&](Point3 const& point) {
        return InsideExtrudedCells(point, l_cells);
      });
      assert(Near(result.solid.volume + result.fluid.volume, 1.0));
      partition_volume += result.solid.volume;
      for (int axis = 0; axis < 3; ++axis) {
        first_moment[axis] += result.solid.volume * result.solid.centroid[axis];
      }
    }
  }
  assert(Near(partition_volume, 3.0));
  assert(Near(first_moment[0] / partition_volume, 5.0 / 6.0));
  assert(Near(first_moment[1] / partition_volume, 5.0 / 6.0));
  assert(Near(first_moment[2] / partition_volume, 0.5));

  std::set<Cell> const u_cells{{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {0, 1, 0},
                               {2, 1, 0}, {0, 2, 0}, {2, 2, 0}};
  auto const u_surface = ExtrudedCells(u_cells);
  VoxelBox const u_voxel{{0.5, 1.25, 0.0}, {2.5, 1.75, 1.0}};
  NonconvexVoxelPartition const u_partition(u_surface, u_voxel);
  auto const u_result = Evaluate(u_partition, [&](Point3 const& point) {
    return InsideExtrudedCells(point, u_cells);
  });
  assert(Near(u_result.solid.volume, 0.5));
  assert(Near(u_result.fluid.volume, 0.5));

  auto const slab = BoxSurface({0.4, -1.0, -1.0}, {0.6, 2.0, 2.0});
  VoxelBox const slab_voxel{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}};
  NonconvexVoxelPartition const slab_partition(slab, slab_voxel);
  bool rejected = false;
  try {
    Evaluate(slab_partition, [](Point3 const& point) {
      return point[0] > 0.4 && point[0] < 0.6;
    });
  } catch (std::invalid_argument const& error) {
    rejected = std::string(error.what()).find("disconnected fluid regions") !=
               std::string::npos;
  }
  assert(rejected);

  double refined_fluid_volume = 0.0;
  double refined_solid_volume = 0.0;
  for (int i = 0; i < 4; ++i) {
    VoxelBox const refined_voxel{{i * 0.25, 0.0, 0.0},
                                 {(i + 1) * 0.25, 1.0, 1.0}};
    NonconvexVoxelPartition const refined_partition(slab, refined_voxel);
    auto const refined = Evaluate(refined_partition, [](Point3 const& point) {
      return point[0] > 0.4 && point[0] < 0.6;
    });
    assert(Near(refined.fluid.volume + refined.solid.volume, 0.25));
    refined_fluid_volume += refined.fluid.volume;
    refined_solid_volume += refined.solid.volume;
  }
  assert(Near(refined_fluid_volume, 0.8));
  assert(Near(refined_solid_volume, 0.2));
}
