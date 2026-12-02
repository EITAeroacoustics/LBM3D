#include "SurfelFluidCells.H"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace lbm3d::preprocess {
namespace {

Point3 Cross(Point3 const& a, Point3 const& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}

double Dot(Point3 const& a, Point3 const& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

struct Plane {
  Point3 normal;
  double offset;
  double tolerance;
};

std::vector<Plane> SurfacePlanes(std::vector<SurfaceTriangle> const& surface,
                                 Point3 const& cell_size) {
  std::vector<Plane> planes;
  planes.reserve(surface.size());
  double const tolerance =
      1.0e-12 * std::max({cell_size[0], cell_size[1], cell_size[2]});
  for (SurfaceTriangle const& triangle : surface) {
    Point3 const& a = triangle.geometry.vertices[0];
    Point3 const& b = triangle.geometry.vertices[1];
    Point3 const& c = triangle.geometry.vertices[2];
    Point3 const normal = Cross({b[0] - a[0], b[1] - a[1], b[2] - a[2]},
                                {c[0] - a[0], c[1] - a[1], c[2] - a[2]});
    double const length = std::sqrt(Dot(normal, normal));
    if (length == 0.0) {
      throw std::invalid_argument(
          "Convex surface contains a degenerate triangle.");
    }
    planes.push_back({normal, Dot(normal, a), tolerance * length});
  }
  return planes;
}

enum class VoxelLocation { Outside, Inside, Intersected };

VoxelLocation LocateVoxel(VoxelBox const& voxel,
                          std::vector<Plane> const& planes) {
  bool inside = true;
  for (Plane const& plane : planes) {
    Point3 minimum{};
    Point3 maximum{};
    for (int d = 0; d < 3; ++d) {
      minimum[d] = plane.normal[d] >= 0.0 ? voxel.lower[d] : voxel.upper[d];
      maximum[d] = plane.normal[d] >= 0.0 ? voxel.upper[d] : voxel.lower[d];
    }
    if (Dot(plane.normal, minimum) - plane.offset > plane.tolerance) {
      return VoxelLocation::Outside;
    }
    inside =
        inside && Dot(plane.normal, maximum) - plane.offset <= -plane.tolerance;
  }
  return inside ? VoxelLocation::Inside : VoxelLocation::Intersected;
}

} // namespace

std::vector<FluidCell>
BuildConvexFluidCells(std::vector<SurfaceTriangle> const& surface,
                      CellRegion const& region) {
  if (surface.empty()) {
    return {};
  }
  Point3 surface_lower = surface.front().geometry.vertices.front();
  Point3 surface_upper = surface_lower;
  std::vector<Triangle> triangles;
  triangles.reserve(surface.size());
  for (SurfaceTriangle const& face : surface) {
    triangles.push_back(face.geometry);
    for (Point3 const& vertex : face.geometry.vertices) {
      for (int d = 0; d < 3; ++d) {
        surface_lower[d] = std::min(surface_lower[d], vertex[d]);
        surface_upper[d] = std::max(surface_upper[d], vertex[d]);
      }
    }
  }
  auto const planes = SurfacePlanes(surface, region.cell_size);
  std::array<int, 3> lower{};
  std::array<int, 3> upper{};
  for (int d = 0; d < 3; ++d) {
    double const first = std::floor(
        (surface_lower[d] - region.domain_lower[d]) / region.cell_size[d]);
    double const last = std::floor((surface_upper[d] - region.domain_lower[d]) /
                                   region.cell_size[d]);
    if (last < region.lower[d] || first > region.upper[d]) {
      return {};
    }
    lower[d] = static_cast<int>(std::max(first, double(region.lower[d])));
    upper[d] = static_cast<int>(std::min(last, double(region.upper[d])));
  }
  double const cell_volume =
      region.cell_size[0] * region.cell_size[1] * region.cell_size[2];
  std::vector<FluidCell> cells;
  for (int k = lower[2]; k <= upper[2]; ++k) {
    for (int j = lower[1]; j <= upper[1]; ++j) {
      for (int i = lower[0]; i <= upper[0]; ++i) {
        std::array<int, 3> const index{i, j, k};
        VoxelBox voxel;
        for (int d = 0; d < 3; ++d) {
          voxel.lower[d] =
              region.domain_lower[d] + index[d] * region.cell_size[d];
          voxel.upper[d] = voxel.lower[d] + region.cell_size[d];
        }
        VoxelLocation const location = LocateVoxel(voxel, planes);
        if (location == VoxelLocation::Outside) {
          continue;
        }
        if (location == VoxelLocation::Inside) {
          cells.push_back({index, 0.0, {}});
          continue;
        }
        VolumeMoment const solid = ConvexSolidVoxelMoment(triangles, voxel);
        if (solid.volume <= 1.0e-12 * cell_volume) {
          continue;
        }
        double const fluid_volume = cell_volume - solid.volume;
        if (fluid_volume <= 1.0e-12 * cell_volume) {
          cells.push_back({index, 0.0, {}});
          continue;
        }
        Point3 fluid_centroid{};
        for (int d = 0; d < 3; ++d) {
          double const cell_center = 0.5 * (voxel.lower[d] + voxel.upper[d]);
          fluid_centroid[d] =
              (cell_volume * cell_center - solid.volume * solid.centroid[d]) /
              fluid_volume;
        }
        cells.push_back({index, fluid_volume, fluid_centroid});
      }
    }
  }
  return cells;
}

} // namespace lbm3d::preprocess
