#include "SurfelFluidCells.H"

#include <algorithm>
#include <cassert>
#include <cmath>

using lbm3d::preprocess::CellRegion;
using lbm3d::preprocess::FluidCell;
using lbm3d::preprocess::Point3;
using lbm3d::preprocess::PreparedConvexSurface;
using lbm3d::preprocess::SurfaceBounds;
using lbm3d::preprocess::SurfaceTriangle;
using lbm3d::preprocess::Triangle;

std::vector<SurfaceTriangle> BoxSurface(Point3 const& lower,
                                        Point3 const& upper) {
  Point3 const p000{lower[0], lower[1], lower[2]};
  Point3 const p001{lower[0], lower[1], upper[2]};
  Point3 const p010{lower[0], upper[1], lower[2]};
  Point3 const p011{lower[0], upper[1], upper[2]};
  Point3 const p100{upper[0], lower[1], lower[2]};
  Point3 const p101{upper[0], lower[1], upper[2]};
  Point3 const p110{upper[0], upper[1], lower[2]};
  Point3 const p111{upper[0], upper[1], upper[2]};
  std::vector<std::array<Point3, 4>> const faces{
      {p000, p001, p011, p010}, {p100, p110, p111, p101},
      {p000, p100, p101, p001}, {p010, p011, p111, p110},
      {p000, p010, p110, p100}, {p001, p101, p111, p011}};
  std::vector<SurfaceTriangle> triangles;
  for (auto const& face : faces) {
    triangles.push_back(
        {triangles.size(), Triangle{{face[0], face[1], face[2]}}});
    triangles.push_back(
        {triangles.size(), Triangle{{face[0], face[2], face[3]}}});
  }
  return triangles;
}

SurfaceBounds BoundsOf(std::vector<SurfaceTriangle> const& surface) {
  SurfaceBounds bounds{surface.front().geometry.vertices.front(),
                       surface.front().geometry.vertices.front()};
  for (auto const& triangle : surface) {
    for (Point3 const& vertex : triangle.geometry.vertices) {
      for (int axis = 0; axis < 3; ++axis) {
        bounds.lower[axis] = std::min(bounds.lower[axis], vertex[axis]);
        bounds.upper[axis] = std::max(bounds.upper[axis], vertex[axis]);
      }
    }
  }
  return bounds;
}

void CheckThinFluidSlabs() {
  for (double const base : {0.0, 96.0, 384.0}) {
    for (double const thickness : {1.0e-8, 1.0e-9, 1.0e-10, 1.0e-11, 2.0e-12}) {
      double const wall = base + 1.0 - thickness;
      auto const surface = BoxSurface({base - 1.0, base - 1.0, base - 1.0},
                                      {wall, base + 2.0, base + 2.0});
      CellRegion const region{{int(base), int(base), int(base)},
                              {int(base), int(base), int(base)},
                              {0.0, 0.0, 0.0},
                              {1.0, 1.0, 1.0}};
      auto const cells =
          PreparedConvexSurface(surface, BoundsOf(surface), region.cell_size)
              .BuildCells(region);
      assert(cells.size() == 1);
      auto const& fluid = cells.front();
      double const expected_volume = base + 1.0 - wall;
      double const expected_centroid = base + 1.0 - 0.5 * expected_volume;
      assert(std::abs(fluid.volume - expected_volume) < 1.0e-14);
      assert(std::abs(fluid.centroid[0] - expected_centroid) < 1.0e-10);
      assert(std::abs(fluid.centroid[1] - base - 0.5) < 1.0e-10);
      assert(std::abs(fluid.centroid[2] - base - 0.5) < 1.0e-10);
      assert(fluid.centroid[0] >= base && fluid.centroid[0] <= base + 1.0);
    }
  }

  double const base = 0.0;
  double const wall = 1.0 - 5.0e-13;
  CellRegion const region{
      {0, 0, 0}, {0, 0, 0}, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}};
  auto const thin_surface = BoxSurface({base - 1.0, base - 1.0, base - 1.0},
                                       {wall, base + 2.0, base + 2.0});
  auto const cells = PreparedConvexSurface(thin_surface, BoundsOf(thin_surface),
                                           region.cell_size)
                         .BuildCells(region);
  assert(cells.size() == 1 && cells.front().volume == 0.0);
}

int main() {
  CheckThinFluidSlabs();
  std::vector<SurfaceTriangle> surface;
  double const center = 5.0;
  double const radius = 3.0;
  for (int sx : {-1, 1}) {
    for (int sy : {-1, 1}) {
      for (int sz : {-1, 1}) {
        Triangle face{{Point3{center + sx * radius, center, center},
                       Point3{center, center + sy * radius, center},
                       Point3{center, center, center + sz * radius}}};
        if (sx * sy * sz < 0) {
          std::swap(face.vertices[1], face.vertices[2]);
        }
        surface.push_back({surface.size(), face});
      }
    }
  }
  CellRegion const whole{
      {0, 0, 0}, {9, 9, 9}, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}};
  PreparedConvexSurface const prepared_surface(surface, BoundsOf(surface),
                                               whole.cell_size);
  auto const all = prepared_surface.BuildCells(whole);
  auto reversed_surface = surface;
  std::reverse(reversed_surface.begin(), reversed_surface.end());
  auto const reordered =
      PreparedConvexSurface(reversed_surface, BoundsOf(reversed_surface),
                            whole.cell_size)
          .BuildCells(whole);
  assert(reordered.size() == all.size());
  for (std::size_t index = 0; index < all.size(); ++index) {
    assert(reordered[index].cell == all[index].cell);
    assert(reordered[index].volume == all[index].volume);
    assert(reordered[index].centroid == all[index].centroid);
  }
  double solid_volume = 0.0;
  int solid_cells = 0;
  int cut_cells = 0;
  for (FluidCell const& cell : all) {
    assert(cell.volume >= 0.0 && cell.volume < 1.0);
    solid_volume += 1.0 - cell.volume;
    if (cell.volume == 0.0) {
      ++solid_cells;
    } else {
      ++cut_cells;
      for (int d = 0; d < 3; ++d) {
        assert(cell.centroid[d] >= cell.cell[d]);
        assert(cell.centroid[d] <= cell.cell[d] + 1);
      }
    }
  }
  assert(solid_cells > 0 && cut_cells > 0);
  assert(std::abs(solid_volume - 4.0 * radius * radius * radius / 3.0) <
         1.0e-10);

  CellRegion left = whole;
  left.upper[0] = 4;
  CellRegion right = whole;
  right.lower[0] = 5;
  auto split = prepared_surface.BuildCells(left);
  auto other = prepared_surface.BuildCells(right);
  split.insert(split.end(), other.begin(), other.end());
  auto by_cell = [](FluidCell const& a, FluidCell const& b) {
    return a.cell < b.cell;
  };
  std::sort(split.begin(), split.end(), by_cell);
  auto sorted_all = all;
  std::sort(sorted_all.begin(), sorted_all.end(), by_cell);
  assert(split.size() == sorted_all.size());
  for (std::size_t index = 0; index < split.size(); ++index) {
    assert(split[index].cell == sorted_all[index].cell);
    assert(split[index].volume == sorted_all[index].volume);
    assert(split[index].centroid == sorted_all[index].centroid);
  }

  auto larger_surface = surface;
  for (auto& face : larger_surface) {
    for (auto& vertex : face.geometry.vertices) {
      for (int d = 0; d < 3; ++d) {
        vertex[d] = 10.0 + 2.0 * (vertex[d] - center);
      }
    }
  }
  CellRegion const larger_region{
      {0, 0, 0}, {19, 19, 19}, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}};
  auto const larger_cells =
      PreparedConvexSurface(larger_surface, BoundsOf(larger_surface),
                            larger_region.cell_size)
          .BuildCells(larger_region);
  int central_solid_cells = 0;
  double larger_solid_volume = 0.0;
  for (FluidCell const& cell : larger_cells) {
    larger_solid_volume += 1.0 - cell.volume;
    if (cell.cell[0] >= 9 && cell.cell[0] <= 10 && cell.cell[1] >= 9 &&
        cell.cell[1] <= 10 && cell.cell[2] >= 9 && cell.cell[2] <= 10) {
      assert(cell.volume == 0.0);
      ++central_solid_cells;
    }
  }
  assert(central_solid_cells == 8);
  assert(std::abs(larger_solid_volume - 8.0 * solid_volume) < 1.0e-9);
}
