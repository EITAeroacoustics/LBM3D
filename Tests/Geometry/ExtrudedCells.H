#ifndef LBM3D_TESTS_GEOMETRY_EXTRUDED_CELLS_H_
#define LBM3D_TESTS_GEOMETRY_EXTRUDED_CELLS_H_

#include "SurfelTypes.H"

#include <algorithm>
#include <array>
#include <cmath>
#include <set>
#include <vector>

namespace lbm3d::tests {

using Cell = std::array<int, 3>;
using preprocess::Point3;
using preprocess::Triangle;

inline void AppendQuad(std::vector<Triangle>& surface, Cell const& cell,
                       int axis, int side) {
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

inline std::vector<Triangle> ExtrudedCells(std::set<Cell> const& occupied) {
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

inline bool InsideExtrudedCells(Point3 const& point,
                                std::set<Cell> const& occupied) {
  Cell cell{};
  for (int axis = 0; axis < 3; ++axis) {
    cell[axis] = static_cast<int>(std::floor(point[axis]));
  }
  return occupied.count(cell) != 0;
}

} // namespace lbm3d::tests

#endif
