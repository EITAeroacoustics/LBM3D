#include "SurfelGeometry.H"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <set>
#include <vector>

using lbm3d::preprocess::ClosedSolidVoxelMoment;
using lbm3d::preprocess::Point3;
using lbm3d::preprocess::Triangle;
using lbm3d::preprocess::VoxelBox;

namespace {

using Cell = std::array<int, 3>;

void AppendQuad(std::vector<Triangle>& surface, Cell const& cell, int axis,
                int side) {
  int const a = (axis + 1) % 3;
  int const b = (axis + 2) % 3;
  std::array<Point3, 4> corners{};
  for (Point3& point : corners) {
    for (int d = 0; d < 3; ++d) {
      point[d] = cell[d];
    }
    point[axis] += side;
  }
  corners[1][a] += 1.0;
  corners[2][a] += 1.0;
  corners[2][b] += 1.0;
  corners[3][b] += 1.0;
  double const orientation =
      (corners[1][a] - corners[0][a]) * (corners[2][b] - corners[0][b]);
  if ((side == 1 ? 1 : -1) * orientation < 0.0) {
    std::swap(corners[1], corners[3]);
  }
  surface.push_back({{corners[0], corners[1], corners[2]}});
  surface.push_back({{corners[0], corners[2], corners[3]}});
}

std::vector<Triangle> LShape() {
  std::set<Cell> const occupied{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
  std::vector<Triangle> surface;
  for (Cell const& cell : occupied) {
    for (int axis = 0; axis < 3; ++axis) {
      for (int side : {0, 1}) {
        Cell neighbor = cell;
        neighbor[axis] += side == 0 ? -1 : 1;
        if (occupied.find(neighbor) == occupied.end()) {
          AppendQuad(surface, cell, axis, side);
        }
      }
    }
  }
  return surface;
}

bool Near(double actual, double expected) {
  return std::abs(actual - expected) < 1.0e-10;
}

} // namespace

int main() {
  auto const surface = LShape();
  assert(surface.size() == 28);
  for (Point3 const origin : {Point3{0.75, 0.75, 0.5}, Point3{5.0, 5.0, 5.0}}) {
    VoxelBox const crossing{{0.5, 0.5, 0.0}, {1.5, 1.5, 1.0}};
    auto const cut = ClosedSolidVoxelMoment(surface, crossing, origin);
    assert(Near(cut.volume, 0.75));
    assert(Near(cut.centroid[0], 11.0 / 12.0));
    assert(Near(cut.centroid[1], 11.0 / 12.0));
    assert(Near(cut.centroid[2], 0.5));

    VoxelBox const thin{{2.0 - 1.0e-9, 0.0, 0.0}, {3.0 - 1.0e-9, 1.0, 1.0}};
    auto const sliver = ClosedSolidVoxelMoment(surface, thin, origin);
    assert(std::abs(sliver.volume - 1.0e-9) < 1.0e-11);

    double total_volume = 0.0;
    Point3 first_moment{};
    for (int i = 0; i < 2; ++i) {
      for (int j = 0; j < 2; ++j) {
        VoxelBox const voxel{{double(i), double(j), 0.0},
                             {double(i + 1), double(j + 1), 1.0}};
        auto const moment = ClosedSolidVoxelMoment(surface, voxel, origin);
        double const expected = i == 1 && j == 1 ? 0.0 : 1.0;
        assert(Near(moment.volume, expected));
        total_volume += moment.volume;
        for (int d = 0; d < 3; ++d) {
          first_moment[d] += moment.volume * moment.centroid[d];
        }
      }
    }
    assert(Near(total_volume, 3.0));
    assert(Near(first_moment[0] / total_volume, 5.0 / 6.0));
    assert(Near(first_moment[1] / total_volume, 5.0 / 6.0));
    assert(Near(first_moment[2] / total_volume, 0.5));
  }
}
