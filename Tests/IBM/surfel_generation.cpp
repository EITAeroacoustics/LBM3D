#include "SurfelGeneration.H"
#include "SurfelPlan.H"

#include <D3Q19.H>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

using lbm3d::preprocess::BuildDirectionalSurfels;
using lbm3d::preprocess::BuildLocalSurfels;
using lbm3d::preprocess::CellRegion;
using lbm3d::preprocess::ClosedSurface;
using lbm3d::preprocess::ComputeSurfaceBounds;
using lbm3d::preprocess::Point3;
using lbm3d::preprocess::SurfaceMayOverlapRegion;
using lbm3d::preprocess::SurfaceTriangle;
using lbm3d::preprocess::SurfelRecord;
using lbm3d::preprocess::Triangle;
using lbm3d::preprocess::ValidateClosedSurface;

namespace {

bool Near(double actual, double expected) {
  return std::abs(actual - expected) < 1.0e-12;
}

void SortByIdentity(std::vector<SurfelRecord>& surfels) {
  std::sort(surfels.begin(), surfels.end(),
            [](SurfelRecord const& a, SurfelRecord const& b) {
              return std::tie(a.triangle_id, a.cell) <
                     std::tie(b.triangle_id, b.cell);
            });
}

} // namespace

int main() {
  CellRegion const whole{
      {0, 0, 0}, {1, 1, 1}, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}};
  std::vector<SurfaceTriangle> sphere;
  double const radius = 0.8;
  for (int sx : {-1, 1}) {
    for (int sy : {-1, 1}) {
      for (int sz : {-1, 1}) {
        Triangle triangle{{Point3{1.0 + sx * radius, 1.0, 1.0},
                           Point3{1.0, 1.0 + sy * radius, 1.0},
                           Point3{1.0, 1.0, 1.0 + sz * radius}}};
        if (sx * sy * sz < 0) {
          std::swap(triangle.vertices[1], triangle.vertices[2]);
        }
        sphere.push_back({100 + sphere.size(), triangle});
      }
    }
  }

  ValidateClosedSurface(sphere);
  ClosedSurface const validated(sphere);
  assert(validated.Triangles().size() == sphere.size());
  for (int d = 0; d < 3; ++d) {
    assert(Near(validated.Bounds().lower[d], 0.2));
    assert(Near(validated.Bounds().upper[d], 1.8));
  }
  auto const surface_bounds = ComputeSurfaceBounds(sphere);
  for (int k = -1; k <= 3; ++k) {
    for (int j = -1; j <= 3; ++j) {
      for (int i = -1; i <= 3; ++i) {
        CellRegion const cell{
            {i, j, k}, {i, j, k}, whole.domain_lower, whole.cell_size};
        if (!SurfaceMayOverlapRegion(surface_bounds, cell)) {
          assert(BuildLocalSurfels(sphere, cell).empty());
        }
      }
    }
  }
  auto rejected = [](std::vector<SurfaceTriangle> const& surface) {
    try {
      ValidateClosedSurface(surface);
    } catch (std::invalid_argument const&) {
      return true;
    }
    return false;
  };
  auto invalid = sphere;
  invalid.pop_back();
  assert(rejected(invalid));
  invalid = sphere;
  std::swap(invalid[0].geometry.vertices[1], invalid[0].geometry.vertices[2]);
  assert(rejected(invalid));
  invalid = sphere;
  for (auto& face : invalid) {
    std::swap(face.geometry.vertices[1], face.geometry.vertices[2]);
  }
  assert(rejected(invalid));
  invalid = sphere;
  invalid[0].id = invalid[1].id;
  assert(rejected(invalid));
  invalid = sphere;
  for (auto face : sphere) {
    face.id += sphere.size();
    invalid.push_back(face);
  }
  assert(rejected(invalid));
  invalid = sphere;
  invalid[0].geometry.vertices[1] = invalid[0].geometry.vertices[0];
  assert(rejected(invalid));
  invalid = sphere;
  invalid[0].geometry.vertices[0][0] = std::numeric_limits<double>::quiet_NaN();
  assert(rejected(invalid));

  auto all = BuildLocalSurfels(sphere, whole);
  std::reverse(sphere.begin(), sphere.end());
  auto reordered = BuildLocalSurfels(sphere, whole);
  SortByIdentity(reordered);
  SortByIdentity(all);
  assert(all.size() == reordered.size());
  for (std::size_t index = 0; index < all.size(); ++index) {
    assert(all[index].triangle_id == reordered[index].triangle_id);
    assert(all[index].cell == reordered[index].cell);
    assert(Near(all[index].geometry.area, reordered[index].geometry.area));
  }
  CellRegion left = whole;
  left.upper[0] = 0;
  CellRegion right = whole;
  right.lower[0] = 1;
  auto split = BuildLocalSurfels(sphere, left);
  auto right_surfels = BuildLocalSurfels(sphere, right);
  split.insert(split.end(), right_surfels.begin(), right_surfels.end());
  assert(all.size() == split.size());
  SortByIdentity(split);
  double total_area = 0.0;
  for (std::size_t index = 0; index < all.size(); ++index) {
    SurfelRecord const& original = all[index];
    SurfelRecord const& repartitioned = split[index];
    assert(original.triangle_id == repartitioned.triangle_id);
    assert(original.cell == repartitioned.cell);
    assert(Near(original.geometry.area, repartitioned.geometry.area));
    total_area += original.geometry.area;
    for (int d = 0; d < 3; ++d) {
      assert(original.geometry.centroid[d] >= original.cell[d]);
      assert(original.geometry.centroid[d] <= original.cell[d] + 1);
    }
    Point3 const& centroid = original.geometry.centroid;
    Point3 const& normal = original.geometry.normal;
    double const radial = (centroid[0] - 1.0) * normal[0] +
                          (centroid[1] - 1.0) * normal[1] +
                          (centroid[2] - 1.0) * normal[2];
    assert(radial > 0.0);
  }
  assert(Near(total_area, 4.0 * std::sqrt(3.0) * radius * radius));

  auto const whole_plan =
      BuildDirectionalSurfels(all, whole.domain_lower, whole.cell_size);
  auto const split_plan =
      BuildDirectionalSurfels(split, whole.domain_lower, whole.cell_size);
  assert(whole_plan.size() == split_plan.size());
  for (std::size_t index = 0; index < whole_plan.size(); ++index) {
    auto const& directional = whole_plan[index];
    auto const& repartitioned = split_plan[index];
    assert(directional.triangle_id == repartitioned.triangle_id);
    assert(directional.surfel_cell == repartitioned.surfel_cell);
    assert(directional.incoming_direction == repartitioned.incoming_direction);
    assert(directional.supports.size() == repartitioned.supports.size());
    assert(directional.supports.size() <= 4);
    int const q = directional.incoming_direction;
    Point3 const sweep{-double(lbm3d::d3q19::cx[q]),
                       -double(lbm3d::d3q19::cy[q]),
                       -double(lbm3d::d3q19::cz[q])};
    double expected_volume = 0.0;
    for (int d = 0; d < 3; ++d) {
      expected_volume += directional.area * sweep[d] * directional.normal[d];
    }
    double volume = 0.0;
    Point3 first_moment{};
    for (std::size_t support = 0; support < directional.supports.size();
         ++support) {
      auto const& overlap = directional.supports[support];
      auto const& other = repartitioned.supports[support];
      assert(overlap.source_cell == other.source_cell);
      assert(Near(overlap.moment.volume, other.moment.volume));
      volume += overlap.moment.volume;
      for (int d = 0; d < 3; ++d) {
        first_moment[d] += overlap.moment.volume * overlap.moment.centroid[d];
      }
    }
    assert(Near(volume, expected_volume));
    for (int d = 0; d < 3; ++d) {
      assert(Near(first_moment[d],
                  volume * (directional.centroid[d] + 0.5 * sweep[d])));
    }
  }

  SurfaceTriangle const grid_face{
      999, Triangle{{Point3{1.0, 0.0, 0.0}, Point3{1.0, 1.0, 0.0},
                     Point3{1.0, 0.0, 1.0}}}};
  auto const face_surfels = BuildLocalSurfels({grid_face}, whole);
  assert(face_surfels.size() == 1);
  assert(face_surfels[0].cell == (std::array<int, 3>{1, 0, 0}));

  CellRegion const stretched{
      {0, 0, 0}, {1, 1, 1}, {5.0, -2.0, 7.0}, {2.0, 0.5, 3.0}};
  SurfaceTriangle const shifted_face{
      1001, Triangle{{Point3{7.0, -2.0, 7.0}, Point3{7.0, -1.5, 7.0},
                      Point3{7.0, -2.0, 10.0}}}};
  auto const stretched_surfels = BuildLocalSurfels({shifted_face}, stretched);
  assert(stretched_surfels.size() == 1);
  assert(stretched_surfels[0].cell == (std::array<int, 3>{1, 0, 0}));
  assert(Near(stretched_surfels[0].geometry.area, 0.75));

  SurfaceTriangle const distant{
      1000, Triangle{{Point3{1.0e30, 0.0, 0.0}, Point3{1.0e30, 1.0, 0.0},
                      Point3{1.0e30, 0.0, 1.0}}}};
  assert(BuildLocalSurfels({distant}, whole).empty());
}
