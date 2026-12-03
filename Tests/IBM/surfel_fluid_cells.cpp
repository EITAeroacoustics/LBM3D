#include "SurfelFluidCells.H"

#include <algorithm>
#include <cassert>
#include <cmath>

using lbm3d::preprocess::BuildConvexFluidCells;
using lbm3d::preprocess::CellRegion;
using lbm3d::preprocess::FluidCell;
using lbm3d::preprocess::Point3;
using lbm3d::preprocess::SurfaceTriangle;
using lbm3d::preprocess::Triangle;

int main() {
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
  auto const all = BuildConvexFluidCells(surface, whole);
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
  auto split = BuildConvexFluidCells(surface, left);
  auto other = BuildConvexFluidCells(surface, right);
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
      BuildConvexFluidCells(larger_surface, larger_region);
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
