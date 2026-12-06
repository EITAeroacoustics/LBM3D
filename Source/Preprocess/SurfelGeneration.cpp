#include "SurfelGeneration.H"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace lbm3d::preprocess {

void ValidateClosedSurface(std::vector<SurfaceTriangle> const& triangles) {
  if (triangles.empty()) {
    throw std::invalid_argument("Surface mesh has no triangles.");
  }
  struct DirectedEdge {
    // Vertices remain owned by triangles throughout this local validation.
    Point3 const* lower;
    Point3 const* upper;
    bool forward;
  };
  std::vector<DirectedEdge> edges;
  edges.reserve(3 * triangles.size());
  std::vector<std::uint64_t> ids;
  ids.reserve(triangles.size());
  Point3 const origin = triangles.front().geometry.vertices[0];
  double signed_volume = 0.0;
  for (SurfaceTriangle const& triangle : triangles) {
    ids.push_back(triangle.id);
    auto const& vertices = triangle.geometry.vertices;
    for (Point3 const& point : vertices) {
      for (double coordinate : point) {
        if (!std::isfinite(coordinate)) {
          throw std::invalid_argument("Surface mesh has nonfinite vertices.");
        }
      }
    }
    Point3 const a{vertices[0][0] - origin[0], vertices[0][1] - origin[1],
                   vertices[0][2] - origin[2]};
    Point3 const b{vertices[1][0] - origin[0], vertices[1][1] - origin[1],
                   vertices[1][2] - origin[2]};
    Point3 const c{vertices[2][0] - origin[0], vertices[2][1] - origin[1],
                   vertices[2][2] - origin[2]};
    Point3 const cross{
        (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]),
        (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]),
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])};
    double const area_squared =
        cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2];
    if (!(area_squared > 0.0)) {
      throw std::invalid_argument("Surface mesh has degenerate triangles.");
    }
    signed_volume +=
        (a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2]) / 6.0;
    for (int edge = 0; edge < 3; ++edge) {
      Point3 const& from = vertices[edge];
      Point3 const& to = vertices[(edge + 1) % 3];
      bool const forward = from < to;
      edges.push_back(forward ? DirectedEdge{&from, &to, true}
                              : DirectedEdge{&to, &from, false});
    }
  }
  std::sort(ids.begin(), ids.end());
  if (std::adjacent_find(ids.begin(), ids.end()) != ids.end()) {
    throw std::invalid_argument("Surface mesh has duplicate triangle IDs.");
  }
  auto same_edge = [](DirectedEdge const& a, DirectedEdge const& b) {
    return *a.lower == *b.lower && *a.upper == *b.upper;
  };
  std::sort(edges.begin(), edges.end(),
            [](DirectedEdge const& a, DirectedEdge const& b) {
              return std::tie(*a.lower, *a.upper) <
                     std::tie(*b.lower, *b.upper);
            });
  for (std::size_t first = 0; first < edges.size();) {
    std::size_t last = first + 1;
    while (last < edges.size() && same_edge(edges[first], edges[last])) {
      ++last;
    }
    if (last - first != 2 || edges[first].forward == edges[first + 1].forward) {
      throw std::invalid_argument(
          "Surface mesh must be closed with consistent face orientation.");
    }
    first = last;
  }
  if (!(signed_volume > 0.0)) {
    throw std::invalid_argument("Surface mesh must face outward.");
  }
}

ClosedSurface::ClosedSurface(std::vector<SurfaceTriangle> triangles)
    : m_triangles(std::move(triangles)) {
  ValidateClosedSurface(m_triangles);
  m_bounds = ComputeSurfaceBounds(m_triangles);
}

SurfaceBounds
ComputeSurfaceBounds(std::vector<SurfaceTriangle> const& triangles) {
  SurfaceBounds bounds{triangles.front().geometry.vertices[0],
                       triangles.front().geometry.vertices[0]};
  for (SurfaceTriangle const& triangle : triangles) {
    for (Point3 const& vertex : triangle.geometry.vertices) {
      for (int d = 0; d < 3; ++d) {
        bounds.lower[d] = std::min(bounds.lower[d], vertex[d]);
        bounds.upper[d] = std::max(bounds.upper[d], vertex[d]);
      }
    }
  }
  return bounds;
}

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
  std::vector<SurfelRecord> surfels;
  for (SurfaceTriangle const& triangle : triangles) {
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
