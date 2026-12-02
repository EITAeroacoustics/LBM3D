#include "D3Q19.H"
#include "SurfelGeometry.H"

#include <array>
#include <cassert>
#include <cmath>
#include <vector>

using lbm3d::preprocess::ClipTriangleToVoxel;
using lbm3d::preprocess::ConvexSolidVoxelVolume;
using lbm3d::preprocess::Point3;
using lbm3d::preprocess::SweptSurfelVoxelOverlap;
using lbm3d::preprocess::Triangle;
using lbm3d::preprocess::VoxelBox;
namespace stencil = lbm3d::d3q19;

namespace {

bool Near(double actual, double expected) {
  return std::abs(actual - expected) < 1.0e-12;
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
  assert(
      Near(SweptSurfelVoxelOverlap(square, {1.0, 0.0, 0.0}, x_neighbor), 0.5));
  assert(SweptSurfelVoxelOverlap(square, {-1.0, 0.0, 0.0}, unit) == 0.0);
  VoxelBox const y_neighbor{{0.0, 1.0, 0.0}, {1.0, 2.0, 1.0}};
  VoxelBox const xy_neighbor{{1.0, 1.0, 0.0}, {2.0, 2.0, 1.0}};
  assert(
      Near(SweptSurfelVoxelOverlap(square, {1.0, 1.0, 0.0}, unit), 3.0 / 8.0));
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

  Point3 const origin{0.0, 0.0, 0.0};
  Point3 const x{1.0, 0.0, 0.0};
  Point3 const y{0.0, 1.0, 0.0};
  Point3 const z{0.0, 0.0, 1.0};
  std::vector<Triangle> const tetrahedron{
      {{x, y, z}}, {{origin, y, x}}, {{origin, x, z}}, {{origin, z, y}}};
  assert(Near(ConvexSolidVoxelVolume(tetrahedron, unit), 1.0 / 6.0));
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

  std::vector<lbm3d::preprocess::ClippedSurfel> surfels;
  for (Triangle const& triangle : tetrahedron) {
    surfels.push_back(ClipTriangleToVoxel(triangle, unit));
  }
  auto voxel_at = [](int i, int j, int k) {
    return VoxelBox{{double(i), double(j), double(k)},
                    {double(i + 1), double(j + 1), double(k + 1)}};
  };
  auto fluid_volume = [&](int i, int j, int k) {
    return 1.0 - ConvexSolidVoxelVolume(tetrahedron, voxel_at(i, j, k));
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
        for (int q = 1; q < lbm3d::d3q19::ndir; ++q) {
          int const source_i = i - lbm3d::d3q19::cx[q];
          int const source_j = j - lbm3d::d3q19::cy[q];
          int const source_k = k - lbm3d::d3q19::cz[q];
          double const direct = fluid_volume(source_i, source_j, source_k) -
                                hit_volume(source_i, source_j, source_k, q);
          double const bounced = hit_volume(i, j, k, lbm3d::d3q19::opposite[q]);
          assert(direct >= -1.0e-12);
          assert(Near(direct + bounced, fluid_volume(i, j, k)));
        }
      }
    }
  }
}
