#include "SurfelGeometry.H"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

using lbm3d::preprocess::ConvexSolidVoxelMoment;
using lbm3d::preprocess::Point3;
using lbm3d::preprocess::Triangle;
using lbm3d::preprocess::VolumeMoment;
using lbm3d::preprocess::VoxelBox;

namespace {

using Cell = std::array<int, 3>;
constexpr double closed_volume_guard_ulps = 256.0;

Point3 Subtract(Point3 const& a, Point3 const& b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

Point3 Cross(Point3 const& a, Point3 const& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}

double Dot(Point3 const& a, Point3 const& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// Research-only nonconvex cut-volume trial; production STL routing is convex.
VolumeMoment ClosedSolidVoxelMoment(std::vector<Triangle> const& surface,
                                    VoxelBox const& voxel,
                                    Point3 const& origin) {
  double volume = 0.0;
  double absolute_volume = 0.0;
  Point3 first_moment{};
  for (Triangle const& face : surface) {
    Point3 const& a = face.vertices[0];
    Point3 const& b = face.vertices[1];
    Point3 const& c = face.vertices[2];
    double const signed_tetra = Dot(
        Subtract(a, origin), Cross(Subtract(b, origin), Subtract(c, origin)));
    if (signed_tetra == 0.0) {
      continue;
    }
    Point3 lower = origin;
    Point3 upper = origin;
    for (Point3 const& point : face.vertices) {
      for (int d = 0; d < 3; ++d) {
        lower[d] = std::min(lower[d], point[d]);
        upper[d] = std::max(upper[d], point[d]);
      }
    }
    bool disjoint = false;
    for (int d = 0; d < 3; ++d) {
      disjoint =
          disjoint || upper[d] <= voxel.lower[d] || lower[d] >= voxel.upper[d];
    }
    if (disjoint) {
      continue;
    }
    std::vector<Triangle> tetrahedron;
    tetrahedron.reserve(4);
    auto append_face = [&](Point3 const& p, Point3 const& q, Point3 const& r,
                           Point3 const& opposite) {
      Triangle triangle{{p, q, r}};
      if (Dot(Cross(Subtract(q, p), Subtract(r, p)), Subtract(opposite, p)) >
          0.0) {
        std::swap(triangle.vertices[1], triangle.vertices[2]);
      }
      tetrahedron.push_back(triangle);
    };
    append_face(a, b, c, origin);
    append_face(origin, a, b, c);
    append_face(origin, b, c, a);
    append_face(origin, c, a, b);
    VolumeMoment const overlap = ConvexSolidVoxelMoment(tetrahedron, voxel);
    double const signed_overlap = std::copysign(overlap.volume, signed_tetra);
    volume += signed_overlap;
    absolute_volume += overlap.volume;
    for (int d = 0; d < 3; ++d) {
      first_moment[d] += signed_overlap * (overlap.centroid[d] - origin[d]);
    }
  }
  double const cell_volume = (voxel.upper[0] - voxel.lower[0]) *
                             (voxel.upper[1] - voxel.lower[1]) *
                             (voxel.upper[2] - voxel.lower[2]);
  double const tolerance = closed_volume_guard_ulps *
                           std::numeric_limits<double>::epsilon() *
                           std::max(cell_volume, absolute_volume);
  if (std::abs(volume) <= tolerance) {
    return {};
  }
  if (volume < -tolerance || volume > cell_volume + tolerance) {
    throw std::runtime_error("Closed surface has invalid voxel volume.");
  }
  VolumeMoment result;
  result.volume = volume;
  for (int d = 0; d < 3; ++d) {
    result.centroid[d] = origin[d] + first_moment[d] / volume;
  }
  return result;
}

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

std::vector<Triangle> ExtrudedCells(std::set<Cell> const& occupied) {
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

std::vector<Triangle> LShape() {
  return ExtrudedCells({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}});
}

std::vector<Triangle> UShape() {
  return ExtrudedCells({{0, 0, 0},
                        {1, 0, 0},
                        {2, 0, 0},
                        {0, 1, 0},
                        {2, 1, 0},
                        {0, 2, 0},
                        {2, 2, 0}});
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
  auto const u_surface = UShape();
  for (Point3 const origin : {Point3{1.5, 1.5, 0.5}, Point3{5.0, 5.0, 5.0}}) {
    VoxelBox const crossing{{0.5, 1.25, 0.0}, {2.5, 1.75, 1.0}};
    auto const cut = ClosedSolidVoxelMoment(u_surface, crossing, origin);
    assert(Near(cut.volume, 0.5));
    assert(Near(cut.centroid[0], 1.5));
    assert(Near(cut.centroid[1], 1.5));
    assert(Near(cut.centroid[2], 0.5));

    double total_volume = 0.0;
    Point3 first_moment{};
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        VoxelBox const voxel{{double(i), double(j), 0.0},
                             {double(i + 1), double(j + 1), 1.0}};
        auto const moment = ClosedSolidVoxelMoment(u_surface, voxel, origin);
        bool const occupied = i == 0 || i == 2 || j == 0;
        assert(Near(moment.volume, occupied ? 1.0 : 0.0));
        total_volume += moment.volume;
        for (int d = 0; d < 3; ++d) {
          first_moment[d] += moment.volume * moment.centroid[d];
        }
      }
    }
    assert(Near(total_volume, 7.0));
    assert(Near(first_moment[0] / total_volume, 1.5));
    assert(Near(first_moment[1] / total_volume, 19.0 / 14.0));
    assert(Near(first_moment[2] / total_volume, 0.5));
  }
}
