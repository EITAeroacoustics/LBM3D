#include "SurfelGeometry.H"
#include "NonconvexVoxelMoment.H"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

using lbm3d::preprocess::ConvexSolidVoxelMoment;
using lbm3d::preprocess::NonconvexFluidVoxelMoment;
using lbm3d::preprocess::NonconvexSolidVoxelMoment;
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

bool InsideExtrudedCells(Point3 const& point, std::set<Cell> const& occupied) {
  Cell cell{};
  for (int axis = 0; axis < 3; ++axis) {
    cell[axis] = static_cast<int>(std::floor(point[axis]));
  }
  return occupied.count(cell) != 0;
}

std::vector<Triangle> VoxelCandidates(std::vector<Triangle> const& surface,
                                      VoxelBox const& voxel) {
  std::vector<Triangle> candidates;
  for (Triangle const& triangle : surface) {
    bool overlaps = true;
    for (int axis = 0; axis < 3; ++axis) {
      double const minimum =
          std::min({triangle.vertices[0][axis], triangle.vertices[1][axis],
                    triangle.vertices[2][axis]});
      double const maximum =
          std::max({triangle.vertices[0][axis], triangle.vertices[1][axis],
                    triangle.vertices[2][axis]});
      overlaps = overlaps && maximum >= voxel.lower[axis] &&
                 minimum <= voxel.upper[axis];
    }
    if (overlaps) {
      candidates.push_back(triangle);
    }
  }
  return candidates;
}

bool Near(double actual, double expected) {
  return std::abs(actual - expected) < 1.0e-10;
}

} // namespace

int main() {
  auto const cube = ExtrudedCells({{0, 0, 0}});
  VoxelBox const cube_voxel{{0.5, 0.25, 0.25}, {1.5, 0.75, 0.75}};
  auto const cube_inside = [](Point3 const& point) {
    return point[0] >= 0.0 && point[0] < 1.0 && point[1] >= 0.0 &&
           point[1] < 1.0 && point[2] >= 0.0 && point[2] < 1.0;
  };
  auto const convex_cube = ConvexSolidVoxelMoment(cube, cube_voxel);
  auto const local_cube =
      NonconvexSolidVoxelMoment(cube, cube_voxel, cube_inside);
  assert(Near(local_cube.volume, convex_cube.volume));
  assert(Near(local_cube.centroid[0], convex_cube.centroid[0]));

  auto const surface = LShape();
  std::set<Cell> const l_occupied{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
  auto const l_inside = [&](Point3 const& point) {
    return InsideExtrudedCells(point, l_occupied);
  };
  assert(surface.size() == 28);
  for (Point3 const origin : {Point3{0.75, 0.75, 0.5}, Point3{5.0, 5.0, 5.0}}) {
    VoxelBox const crossing{{0.5, 0.5, 0.0}, {1.5, 1.5, 1.0}};
    auto const cut = ClosedSolidVoxelMoment(surface, crossing, origin);
    assert(Near(cut.volume, 0.75));
    assert(Near(cut.centroid[0], 11.0 / 12.0));
    assert(Near(cut.centroid[1], 11.0 / 12.0));
    assert(Near(cut.centroid[2], 0.5));
    auto const local_solid =
        NonconvexSolidVoxelMoment(surface, crossing, l_inside);
    auto const local_fluid =
        NonconvexFluidVoxelMoment(surface, crossing, l_inside);
    assert(Near(local_solid.volume, 0.75));
    assert(Near(local_solid.centroid[0], 11.0 / 12.0));
    assert(Near(local_solid.centroid[1], 11.0 / 12.0));
    assert(Near(local_fluid.volume, 0.25));
    assert(Near(local_fluid.centroid[0], 1.25));
    assert(Near(local_fluid.centroid[1], 1.25));

    VoxelBox const thin{{2.0 - 1.0e-9, 0.0, 0.0}, {3.0 - 1.0e-9, 1.0, 1.0}};
    auto const sliver = ClosedSolidVoxelMoment(surface, thin, origin);
    assert(std::abs(sliver.volume - 1.0e-9) < 1.0e-11);
    auto const local_sliver =
        NonconvexSolidVoxelMoment(surface, thin, l_inside);
    assert(std::abs(local_sliver.volume - 1.0e-9) < 1.0e-11);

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
  std::vector<Triangle> const no_local_triangles;
  VoxelBox const fully_solid{{0.1, 0.1, 0.1}, {0.9, 0.9, 0.9}};
  VoxelBox const fully_fluid{{1.1, 1.1, 0.1}, {1.9, 1.9, 0.9}};
  assert(
      Near(NonconvexSolidVoxelMoment(no_local_triangles, fully_solid, l_inside)
               .volume,
           0.512));
  assert(
      Near(NonconvexFluidVoxelMoment(no_local_triangles, fully_fluid, l_inside)
               .volume,
           0.512));
  std::vector<Triangle> reordered = surface;
  std::reverse(reordered.begin(), reordered.end());
  VoxelBox const crossing{{0.5, 0.5, 0.0}, {1.5, 1.5, 1.0}};
  assert(Near(NonconvexSolidVoxelMoment(reordered, crossing, l_inside).volume,
              0.75));
  auto const local_candidates = VoxelCandidates(surface, crossing);
  assert(local_candidates.size() < surface.size());
  auto const candidate_moment =
      NonconvexSolidVoxelMoment(local_candidates, crossing, l_inside);
  assert(Near(candidate_moment.volume, 0.75));
  assert(Near(candidate_moment.centroid[0], 11.0 / 12.0));
  constexpr double translation = 1.0e6;
  for (Triangle& triangle : reordered) {
    for (Point3& vertex : triangle.vertices) {
      for (double& coordinate : vertex) {
        coordinate += translation;
      }
    }
  }
  VoxelBox translated_voxel = crossing;
  for (int axis = 0; axis < 3; ++axis) {
    translated_voxel.lower[axis] += translation;
    translated_voxel.upper[axis] += translation;
  }
  auto const translated_inside = [&](Point3 point) {
    for (double& coordinate : point) {
      coordinate -= translation;
    }
    return l_inside(point);
  };
  auto const translated_moment =
      NonconvexSolidVoxelMoment(reordered, translated_voxel, translated_inside);
  assert(Near(translated_moment.volume, 0.75));
  assert(Near(translated_moment.centroid[0] - translation, 11.0 / 12.0));

  double const angle = std::acos(-1.0) / 6.0;
  double const cosine = std::cos(angle);
  double const sine = std::sin(angle);
  std::vector<Triangle> rotated = surface;
  for (Triangle& triangle : rotated) {
    for (Point3& vertex : triangle.vertices) {
      double const x = vertex[0];
      double const y = vertex[1];
      vertex[0] = cosine * x - sine * y;
      vertex[1] = sine * x + cosine * y;
    }
  }
  auto const rotated_inside = [&](Point3 const& point) {
    return l_inside({cosine * point[0] + sine * point[1],
                     -sine * point[0] + cosine * point[1], point[2]});
  };
  VoxelBox const rotated_voxel{{-0.2, 0.2, 0.0}, {0.8, 1.2, 1.0}};
  auto const rotated_reference =
      ClosedSolidVoxelMoment(rotated, rotated_voxel, {0.5, 0.5, 0.5});
  auto const rotated_local =
      NonconvexSolidVoxelMoment(rotated, rotated_voxel, rotated_inside);
  assert(std::abs(rotated_reference.volume - rotated_local.volume) < 1.0e-10);
  for (int axis = 0; axis < 3; ++axis) {
    assert(std::abs(rotated_reference.centroid[axis] -
                    rotated_local.centroid[axis]) < 1.0e-10);
  }
  auto const u_surface = UShape();
  std::set<Cell> const u_occupied{{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {0, 1, 0},
                                  {2, 1, 0}, {0, 2, 0}, {2, 2, 0}};
  auto const u_inside = [&](Point3 const& point) {
    return InsideExtrudedCells(point, u_occupied);
  };
  for (Point3 const origin : {Point3{1.5, 1.5, 0.5}, Point3{5.0, 5.0, 5.0}}) {
    VoxelBox const crossing{{0.5, 1.25, 0.0}, {2.5, 1.75, 1.0}};
    auto const cut = ClosedSolidVoxelMoment(u_surface, crossing, origin);
    assert(Near(cut.volume, 0.5));
    assert(Near(cut.centroid[0], 1.5));
    assert(Near(cut.centroid[1], 1.5));
    assert(Near(cut.centroid[2], 0.5));
    auto const local_solid =
        NonconvexSolidVoxelMoment(u_surface, crossing, u_inside);
    auto const local_fluid =
        NonconvexFluidVoxelMoment(u_surface, crossing, u_inside);
    assert(Near(local_solid.volume, 0.5));
    assert(Near(local_solid.centroid[0], 1.5));
    assert(Near(local_solid.centroid[1], 1.5));
    assert(Near(local_fluid.volume, 0.5));
    assert(Near(local_fluid.centroid[0], 1.5));
    assert(Near(local_fluid.centroid[1], 1.5));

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
