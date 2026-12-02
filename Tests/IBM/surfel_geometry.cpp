#include "D3Q19.H"
#include "SurfelGeometry.H"

#include <array>
#include <cassert>
#include <cmath>
#include <utility>
#include <vector>

using lbm3d::preprocess::ClipTriangleToVoxel;
using lbm3d::preprocess::ConvexSolidVoxelMoment;
using lbm3d::preprocess::ConvexSolidVoxelVolume;
using lbm3d::preprocess::Point3;
using lbm3d::preprocess::SweptSurfelVoxelMoment;
using lbm3d::preprocess::SweptSurfelVoxelOverlap;
using lbm3d::preprocess::Triangle;
using lbm3d::preprocess::VoxelBox;
namespace stencil = lbm3d::d3q19;

namespace {

bool Near(double actual, double expected) {
  return std::abs(actual - expected) < 1.0e-12;
}

Point3 MidpointOnSphere(Point3 const& a, Point3 const& b) {
  Point3 midpoint{0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]),
                  0.5 * (a[2] + b[2])};
  double const length =
      std::sqrt(midpoint[0] * midpoint[0] + midpoint[1] * midpoint[1] +
                midpoint[2] * midpoint[2]);
  for (double& component : midpoint) {
    component /= length;
  }
  return midpoint;
}

std::vector<Triangle> SphereFacets(int subdivisions, Point3 const& center,
                                   double radius) {
  std::vector<Triangle> faces;
  for (int sx : {-1, 1}) {
    for (int sy : {-1, 1}) {
      for (int sz : {-1, 1}) {
        Triangle face{{Point3{double(sx), 0.0, 0.0},
                       Point3{0.0, double(sy), 0.0},
                       Point3{0.0, 0.0, double(sz)}}};
        if (sx * sy * sz < 0) {
          std::swap(face.vertices[1], face.vertices[2]);
        }
        faces.push_back(face);
      }
    }
  }
  for (int level = 0; level < subdivisions; ++level) {
    std::vector<Triangle> refined;
    refined.reserve(4 * faces.size());
    for (Triangle const& face : faces) {
      auto const& a = face.vertices[0];
      auto const& b = face.vertices[1];
      auto const& c = face.vertices[2];
      Point3 const ab = MidpointOnSphere(a, b);
      Point3 const bc = MidpointOnSphere(b, c);
      Point3 const ca = MidpointOnSphere(c, a);
      refined.push_back({{a, ab, ca}});
      refined.push_back({{ab, b, bc}});
      refined.push_back({{ca, bc, c}});
      refined.push_back({{ab, bc, ca}});
    }
    faces = std::move(refined);
  }
  for (Triangle& face : faces) {
    for (Point3& vertex : face.vertices) {
      for (int d = 0; d < 3; ++d) {
        vertex[d] = center[d] + radius * vertex[d];
      }
    }
  }
  return faces;
}

void CheckDetailedBalance(std::vector<Triangle> const& surface) {
  VoxelBox const unit{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}};
  std::vector<lbm3d::preprocess::ClippedSurfel> surfels;
  for (Triangle const& triangle : surface) {
    surfels.push_back(ClipTriangleToVoxel(triangle, unit));
  }
  for (auto const& surfel : surfels) {
    for (double direction : {-1.0, 1.0}) {
      Point3 const sweep{direction, direction, 0.0};
      double const projected =
          direction * (surfel.normal[0] + surfel.normal[1]);
      if (projected <= 1.0e-12 * std::sqrt(2.0)) {
        continue;
      }
      double total = 0.0;
      Point3 first_moment{};
      for (int i = -1; i <= 2; ++i) {
        for (int j = -1; j <= 2; ++j) {
          for (int k = -1; k <= 2; ++k) {
            VoxelBox const box{{double(i), double(j), double(k)},
                               {double(i + 1), double(j + 1), double(k + 1)}};
            auto const overlap = SweptSurfelVoxelMoment(surfel, sweep, box);
            total += overlap.volume;
            for (int d = 0; d < 3; ++d) {
              first_moment[d] += overlap.volume * overlap.centroid[d];
            }
          }
        }
      }
      assert(Near(total, surfel.area * projected));
      for (int d = 0; d < 3; ++d) {
        assert(Near(first_moment[d],
                    total * (surfel.centroid[d] + 0.5 * sweep[d])));
      }
    }
  }
  auto voxel_at = [](int i, int j, int k) {
    return VoxelBox{{double(i), double(j), double(k)},
                    {double(i + 1), double(j + 1), double(k + 1)}};
  };
  auto fluid_volume = [&](int i, int j, int k) {
    return 1.0 - ConvexSolidVoxelVolume(surface, voxel_at(i, j, k));
  };
  auto hit_volume = [&](int i, int j, int k, int q) {
    double total = 0.0;
    for (auto const& surfel : surfels) {
      double const approach = stencil::cx[q] * surfel.normal[0] +
                              stencil::cy[q] * surfel.normal[1] +
                              stencil::cz[q] * surfel.normal[2];
      if (approach < 0.0) {
        total += SweptSurfelVoxelOverlap(surfel,
                                         Point3{-double(stencil::cx[q]),
                                                -double(stencil::cy[q]),
                                                -double(stencil::cz[q])},
                                         voxel_at(i, j, k));
      }
    }
    return total;
  };
  for (int i = 0; i <= 1; ++i) {
    for (int j = 0; j <= 1; ++j) {
      for (int k = 0; k <= 1; ++k) {
        for (int q = 1; q < stencil::ndir; ++q) {
          int const source_i = i - stencil::cx[q];
          int const source_j = j - stencil::cy[q];
          int const source_k = k - stencil::cz[q];
          double const direct = fluid_volume(source_i, source_j, source_k) -
                                hit_volume(source_i, source_j, source_k, q);
          double const bounced = hit_volume(i, j, k, stencil::opposite[q]);
          assert(direct >= -1.0e-12);
          assert(Near(direct + bounced, fluid_volume(i, j, k)));
        }
      }
    }
  }
}

} // namespace

int main() {
  VoxelBox const unit{{0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}};

  Triangle const axial{
      {{{0.5, -1.0, -1.0}, {0.5, 3.0, -1.0}, {0.5, -1.0, 3.0}}}};
  auto const square = ClipTriangleToVoxel(axial, unit);
  assert(Near(square.area, 1.0));
  assert(Near(square.centroid[0], 0.5));
  assert(Near(square.centroid[1], 0.5));
  assert(Near(square.centroid[2], 0.5));
  assert(Near(square.normal[0], 1.0));
  VoxelBox const x_neighbor{{1.0, 0.0, 0.0}, {2.0, 1.0, 1.0}};
  assert(Near(SweptSurfelVoxelOverlap(square, {1.0, 0.0, 0.0}, unit), 0.5));
  auto const axial_moment =
      SweptSurfelVoxelMoment(square, {1.0, 0.0, 0.0}, unit);
  assert(Near(axial_moment.volume, 0.5));
  assert(Near(axial_moment.centroid[0], 0.75));
  assert(Near(axial_moment.centroid[1], 0.5));
  assert(Near(axial_moment.centroid[2], 0.5));
  assert(
      Near(SweptSurfelVoxelOverlap(square, {1.0, 0.0, 0.0}, x_neighbor), 0.5));
  assert(SweptSurfelVoxelOverlap(square, {-1.0, 0.0, 0.0}, unit) == 0.0);
  VoxelBox const y_neighbor{{0.0, 1.0, 0.0}, {1.0, 2.0, 1.0}};
  VoxelBox const xy_neighbor{{1.0, 1.0, 0.0}, {2.0, 2.0, 1.0}};
  assert(
      Near(SweptSurfelVoxelOverlap(square, {1.0, 1.0, 0.0}, unit), 3.0 / 8.0));
  auto const diagonal_moment =
      SweptSurfelVoxelMoment(square, {1.0, 1.0, 0.0}, unit);
  assert(Near(diagonal_moment.centroid[0], 13.0 / 18.0));
  assert(Near(diagonal_moment.centroid[1], 11.0 / 18.0));
  assert(Near(diagonal_moment.centroid[2], 0.5));
  assert(Near(SweptSurfelVoxelOverlap(square, {1.0, 1.0, 0.0}, x_neighbor),
              1.0 / 8.0));
  assert(Near(SweptSurfelVoxelOverlap(square, {1.0, 1.0, 0.0}, y_neighbor),
              1.0 / 8.0));
  assert(Near(SweptSurfelVoxelOverlap(square, {1.0, 1.0, 0.0}, xy_neighbor),
              3.0 / 8.0));

  Triangle const oblique{
      {{{3.5, -1.0, -1.0}, {-1.0, 3.5, -1.0}, {-1.0, -1.0, 3.5}}}};
  auto const hexagon = ClipTriangleToVoxel(oblique, unit);
  assert(Near(hexagon.area, 3.0 * std::sqrt(3.0) / 4.0));
  for (int d = 0; d < 3; ++d) {
    assert(Near(hexagon.centroid[d], 0.5));
    assert(Near(hexagon.normal[d], 1.0 / std::sqrt(3.0)));
  }
  assert(
      Near(SweptSurfelVoxelOverlap(hexagon, {1.0, 0.0, 0.0}, unit), 3.0 / 8.0));
  assert(Near(SweptSurfelVoxelOverlap(hexagon, {1.0, 0.0, 0.0}, x_neighbor),
              3.0 / 8.0));
  std::array<Point3, 4> const sweeps{
      Point3{1.0, 0.0, 0.0}, Point3{0.0, 1.0, 0.0}, Point3{0.0, 0.0, 1.0},
      Point3{1.0, 1.0, 0.0}};
  for (auto const& sweep : sweeps) {
    double overlap_sum = 0.0;
    for (int i = -1; i <= 2; ++i) {
      for (int j = -1; j <= 2; ++j) {
        for (int k = -1; k <= 2; ++k) {
          VoxelBox const box{{double(i), double(j), double(k)},
                             {double(i + 1), double(j + 1), double(k + 1)}};
          overlap_sum += SweptSurfelVoxelOverlap(hexagon, sweep, box);
        }
      }
    }
    double const projected_sweep = sweep[0] * hexagon.normal[0] +
                                   sweep[1] * hexagon.normal[1] +
                                   sweep[2] * hexagon.normal[2];
    assert(Near(overlap_sum, hexagon.area * projected_sweep));
  }

  Triangle const lower{{{{0.5, 0.0, 0.0}, {0.5, 1.0, 0.0}, {0.5, 0.0, 1.0}}}};
  Triangle const upper{{{{0.5, 1.0, 1.0}, {0.5, 0.0, 1.0}, {0.5, 1.0, 0.0}}}};
  auto const a = ClipTriangleToVoxel(lower, unit);
  auto const b = ClipTriangleToVoxel(upper, unit);
  assert(Near(a.area, 0.5));
  assert(Near(b.area, 0.5));
  assert(Near(a.area + b.area, square.area));

  Triangle const tiled{{{{1.5, 0.0, 0.0}, {0.0, 1.5, 0.0}, {0.0, 0.0, 1.5}}}};
  double tiled_area = 0.0;
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      for (int k = 0; k < 2; ++k) {
        VoxelBox const box{{double(i), double(j), double(k)},
                           {double(i + 1), double(j + 1), double(k + 1)}};
        tiled_area += ClipTriangleToVoxel(tiled, box).area;
      }
    }
  }
  assert(Near(tiled_area, 1.125 * std::sqrt(3.0)));

  Triangle const grid_face{
      {{{1.0, -1.0, -1.0}, {1.0, 3.0, -1.0}, {1.0, -1.0, 3.0}}}};
  assert(ClipTriangleToVoxel(grid_face, unit).area == 0.0);
  assert(Near(ClipTriangleToVoxel(grid_face, x_neighbor).area, 1.0));

  Triangle const outside{{{{2.0, 0.0, 0.0}, {2.0, 1.0, 0.0}, {2.0, 0.0, 1.0}}}};
  assert(ClipTriangleToVoxel(outside, unit).area == 0.0);

  auto const grid_aligned_sphere = SphereFacets(1, {12.0, 12.0, 12.0}, 5.0);
  VoxelBox const tangent_cell{{14.0, 12.0, 8.0}, {15.0, 13.0, 9.0}};
  assert(ClipTriangleToVoxel(grid_aligned_sphere[18], tangent_cell).area ==
         0.0);

  Point3 const origin{0.0, 0.0, 0.0};
  Point3 const x{1.0, 0.0, 0.0};
  Point3 const y{0.0, 1.0, 0.0};
  Point3 const z{0.0, 0.0, 1.0};
  std::vector<Triangle> const tetrahedron{
      {{x, y, z}}, {{origin, y, x}}, {{origin, x, z}}, {{origin, z, y}}};
  assert(Near(ConvexSolidVoxelVolume(tetrahedron, unit), 1.0 / 6.0));
  auto const tetra_moment = ConvexSolidVoxelMoment(tetrahedron, unit);
  for (double coordinate : tetra_moment.centroid) {
    assert(Near(coordinate, 0.25));
    double const fluid_centroid =
        (0.5 - tetra_moment.volume * coordinate) / (1.0 - tetra_moment.volume);
    assert(Near(fluid_centroid, 11.0 / 20.0));
  }
  VoxelBox const half{{0.0, 0.0, 0.0}, {0.5, 0.5, 0.5}};
  assert(Near(ConvexSolidVoxelVolume(tetrahedron, half), 5.0 / 48.0));
  double solid_volume = 0.0;
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      for (int k = 0; k < 2; ++k) {
        VoxelBox const box{{0.5 * i, 0.5 * j, 0.5 * k},
                           {0.5 * (i + 1), 0.5 * (j + 1), 0.5 * (k + 1)}};
        solid_volume += ConvexSolidVoxelVolume(tetrahedron, box);
      }
    }
  }
  assert(Near(solid_volume, 1.0 / 6.0));
  assert(ConvexSolidVoxelVolume(tetrahedron, xy_neighbor) == 0.0);

  double previous_sphere_volume = 0.0;
  double previous_sphere_area = 0.0;
  double const sphere_radius = 0.45;
  double const sphere_volume = 4.0 * std::acos(-1.0) * sphere_radius *
                               sphere_radius * sphere_radius / 3.0;
  double const sphere_area =
      4.0 * std::acos(-1.0) * sphere_radius * sphere_radius;
  for (int level = 0; level <= 3; ++level) {
    auto const sphere = SphereFacets(level, {0.5, 0.5, 0.5}, sphere_radius);
    for (Triangle const& face : sphere) {
      auto const& a = face.vertices[0];
      auto const& b = face.vertices[1];
      auto const& c = face.vertices[2];
      Point3 const ab{b[0] - a[0], b[1] - a[1], b[2] - a[2]};
      Point3 const ac{c[0] - a[0], c[1] - a[1], c[2] - a[2]};
      Point3 const normal{ab[1] * ac[2] - ab[2] * ac[1],
                          ab[2] * ac[0] - ab[0] * ac[2],
                          ab[0] * ac[1] - ab[1] * ac[0]};
      for (Triangle const& other : sphere) {
        for (Point3 const& vertex : other.vertices) {
          double const side = normal[0] * (vertex[0] - a[0]) +
                              normal[1] * (vertex[1] - a[1]) +
                              normal[2] * (vertex[2] - a[2]);
          assert(side <= 1.0e-12);
        }
      }
    }
    double const volume = ConvexSolidVoxelVolume(sphere, unit);
    auto const sphere_moment = ConvexSolidVoxelMoment(sphere, unit);
    assert(Near(sphere_moment.volume, volume));
    for (double coordinate : sphere_moment.centroid) {
      assert(Near(coordinate, 0.5));
    }
    double mesh_volume = 0.0;
    double mesh_area = 0.0;
    for (Triangle const& face : sphere) {
      auto const& a = face.vertices[0];
      auto const& b = face.vertices[1];
      auto const& c = face.vertices[2];
      mesh_volume += (a[0] * (b[1] * c[2] - b[2] * c[1]) +
                      a[1] * (b[2] * c[0] - b[0] * c[2]) +
                      a[2] * (b[0] * c[1] - b[1] * c[0])) /
                     6.0;
      mesh_area += ClipTriangleToVoxel(face, unit).area;
    }
    assert(Near(volume, mesh_volume));
    assert(volume > previous_sphere_volume);
    assert(volume < sphere_volume);
    assert(mesh_area > previous_sphere_area);
    assert(mesh_area < sphere_area);
    previous_sphere_volume = volume;
    previous_sphere_area = mesh_area;
  }

  CheckDetailedBalance(tetrahedron);
  CheckDetailedBalance(SphereFacets(1, {0.5, 0.5, 0.5}, sphere_radius));
}
