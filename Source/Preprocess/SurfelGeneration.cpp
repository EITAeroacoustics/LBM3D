#include "SurfelGeneration.H"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace lbm3d::preprocess {

bool SurfaceMayOverlapRegion(SurfaceBounds const& bounds,
                             CellRegion const& region) {
  for (int d = 0; d < 3; ++d) {
    double const first_cell = std::floor(
        (bounds.lower[d] - region.domain_lower[d]) / region.cell_size[d]);
    double const last_cell = std::floor(
        (bounds.upper[d] - region.domain_lower[d]) / region.cell_size[d]);
    if (last_cell < region.lower[d] || first_cell > region.upper[d]) {
      return false;
    }
  }
  return true;
}

std::vector<SurfelRecord>
BuildLocalSurfels(std::vector<SurfaceTriangle> const& triangles,
                  CellRegion const& region,
                  SurfelTolerances const& tolerances) {
  std::vector<SurfaceTriangle const*> views;
  views.reserve(triangles.size());
  for (SurfaceTriangle const& triangle : triangles) {
    views.push_back(&triangle);
  }
  return BuildLocalSurfels(views, region, tolerances);
}

std::vector<SurfelRecord>
BuildLocalSurfels(std::vector<SurfaceTriangle const*> const& triangles,
                  CellRegion const& region,
                  SurfelTolerances const& tolerances) {
  std::vector<SurfelRecord> surfels;
  for (SurfaceTriangle const* candidate : triangles) {
    SurfaceTriangle const& triangle = *candidate;
    std::array<int, 3> first{};
    std::array<int, 3> last{};
    bool overlaps_region = true;
    for (int d = 0; d < 3; ++d) {
      double minimum = triangle.geometry.vertices[0][d];
      double maximum = minimum;
      for (Point3 const& vertex : triangle.geometry.vertices) {
        minimum = std::min(minimum, vertex[d]);
        maximum = std::max(maximum, vertex[d]);
      }
      double const first_cell =
          std::floor((minimum - region.domain_lower[d]) / region.cell_size[d]);
      double const last_cell =
          std::floor((maximum - region.domain_lower[d]) / region.cell_size[d]);
      if (last_cell < region.lower[d] || first_cell > region.upper[d]) {
        overlaps_region = false;
        break;
      }
      first[d] =
          static_cast<int>(std::max(first_cell, double(region.lower[d])));
      last[d] = static_cast<int>(std::min(last_cell, double(region.upper[d])));
    }
    if (!overlaps_region) {
      continue;
    }
    for (int k = first[2]; k <= last[2]; ++k) {
      for (int j = first[1]; j <= last[1]; ++j) {
        for (int i = first[0]; i <= last[0]; ++i) {
          std::array<int, 3> const cell{i, j, k};
          VoxelBox voxel;
          for (int d = 0; d < 3; ++d) {
            voxel.lower[d] =
                region.domain_lower[d] + cell[d] * region.cell_size[d];
            voxel.upper[d] = voxel.lower[d] + region.cell_size[d];
          }
          ClippedSurfel geometry =
              ClipTriangleToVoxel(triangle.geometry, voxel, tolerances);
          if (geometry.area > 0.0) {
            surfels.push_back({triangle.id, cell, std::move(geometry)});
          }
        }
      }
    }
  }
  return surfels;
}

} // namespace lbm3d::preprocess
