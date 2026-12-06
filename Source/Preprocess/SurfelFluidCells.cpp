#include "SurfelFluidCells.H"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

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
  double length;
};

std::vector<Plane>
SurfacePlanes(std::vector<SurfaceTriangle const*> const& surface,
              Point3 const& cell_size, SurfelTolerances const& tolerances) {
  std::vector<Plane> planes;
  planes.reserve(surface.size());
  double const tolerance = tolerances.clipping_fraction *
                           std::max({cell_size[0], cell_size[1], cell_size[2]});
  for (SurfaceTriangle const* triangle : surface) {
    Point3 const& a = triangle->geometry.vertices[0];
    Point3 const& b = triangle->geometry.vertices[1];
    Point3 const& c = triangle->geometry.vertices[2];
    Point3 const normal = Cross({b[0] - a[0], b[1] - a[1], b[2] - a[2]},
                                {c[0] - a[0], c[1] - a[1], c[2] - a[2]});
    double const length = std::sqrt(Dot(normal, normal));
    if (length == 0.0) {
      throw std::invalid_argument(
          "Convex surface contains a degenerate triangle.");
    }
    planes.push_back({normal, Dot(normal, a), tolerance * length, length});
  }
  return planes;
}

double InteriorRadiusSquared(Point3 const& center, Point3 const& surface_lower,
                             Point3 const& surface_upper,
                             std::vector<Plane> const& planes) {
  double clearance = std::numeric_limits<double>::max();
  double coordinate_scale = 1.0;
  for (int d = 0; d < 3; ++d) {
    coordinate_scale =
        std::max({coordinate_scale, std::abs(center[d]),
                  std::abs(surface_lower[d]), std::abs(surface_upper[d])});
  }
  for (Plane const& plane : planes) {
    double const distance =
        (plane.offset - Dot(plane.normal, center) - plane.tolerance) /
        plane.length;
    clearance = std::min(clearance, distance);
  }
  // Stay well away from every face so rounding cannot change a cut cell.
  double const guard = surface_radius_guard_ulps *
                       std::numeric_limits<double>::epsilon() *
                       coordinate_scale;
  double const radius = interior_radius_retention * (clearance - guard);
  return std::isfinite(radius) && radius > 0.0 ? radius * radius : 0.0;
}

bool ClearlyInside(VoxelBox const& voxel, Point3 const& center,
                   double radius_squared) {
  if (radius_squared <= 0.0) {
    return false;
  }
  double farthest_squared = 0.0;
  for (int d = 0; d < 3; ++d) {
    double const distance = std::max(std::abs(voxel.lower[d] - center[d]),
                                     std::abs(voxel.upper[d] - center[d]));
    farthest_squared += distance * distance;
  }
  return farthest_squared < radius_squared;
}

bool ClearlyOutside(VoxelBox const& voxel, Point3 const& center,
                    double radius_squared) {
  double nearest_squared = 0.0;
  for (int d = 0; d < 3; ++d) {
    double const distance =
        std::max({voxel.lower[d] - center[d], center[d] - voxel.upper[d], 0.0});
    nearest_squared += distance * distance;
  }
  return nearest_squared > radius_squared;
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

struct PreparedConvexSurface::Data {
  Point3 surface_lower{};
  Point3 surface_upper{};
  Point3 center{};
  Point3 cell_size{};
  double outer_radius_squared = 0.0;
  double interior_radius_squared = 0.0;
  double cell_volume = 0.0;
  SurfelTolerances tolerances;
  std::vector<Plane> planes;
  std::vector<Triangle> triangles;
};

PreparedConvexSurface::PreparedConvexSurface(
    std::vector<SurfaceTriangle> const& surface, Point3 const& cell_size,
    SurfelTolerances const& tolerances) {
  if (surface.empty()) {
    return;
  }
  auto prepared = std::make_unique<Data>();
  prepared->cell_size = cell_size;
  prepared->tolerances = tolerances;
  std::vector<SurfaceTriangle const*> ordered_surface;
  ordered_surface.reserve(surface.size());
  for (SurfaceTriangle const& triangle : surface) {
    ordered_surface.push_back(&triangle);
  }
  std::sort(ordered_surface.begin(), ordered_surface.end(),
            [](SurfaceTriangle const* a, SurfaceTriangle const* b) {
              return a->id < b->id;
            });
  Point3 surface_lower = ordered_surface.front()->geometry.vertices.front();
  Point3 surface_upper = surface_lower;
  for (SurfaceTriangle const* face : ordered_surface) {
    for (Point3 const& vertex : face->geometry.vertices) {
      for (int d = 0; d < 3; ++d) {
        surface_lower[d] = std::min(surface_lower[d], vertex[d]);
        surface_upper[d] = std::max(surface_upper[d], vertex[d]);
      }
    }
  }
  prepared->surface_lower = surface_lower;
  prepared->surface_upper = surface_upper;
  Point3 const anchor = ordered_surface.front()->geometry.vertices.front();
  // The vertex mean is a convex combination and lies inside a convex solid.
  Point3 center_offset{};
  double vertex_count = 0.0;
  for (SurfaceTriangle const* face : ordered_surface) {
    for (Point3 const& vertex : face->geometry.vertices) {
      vertex_count += 1.0;
      for (int d = 0; d < 3; ++d) {
        double const offset = vertex[d] - anchor[d];
        center_offset[d] += (offset - center_offset[d]) / vertex_count;
      }
    }
  }
  Point3 center = anchor;
  for (int d = 0; d < 3; ++d) {
    center[d] += center_offset[d];
  }
  prepared->center = center;
  double outer_radius_squared = 0.0;
  double coordinate_scale = 1.0;
  for (SurfaceTriangle const* face : ordered_surface) {
    for (Point3 const& vertex : face->geometry.vertices) {
      double distance_squared = 0.0;
      for (int d = 0; d < 3; ++d) {
        double const distance = vertex[d] - center[d];
        distance_squared += distance * distance;
        coordinate_scale = std::max(coordinate_scale, std::abs(vertex[d]));
      }
      outer_radius_squared = std::max(outer_radius_squared, distance_squared);
    }
  }
  double const outer_radius = std::sqrt(outer_radius_squared) +
                              surface_radius_guard_ulps *
                                  std::numeric_limits<double>::epsilon() *
                                  coordinate_scale;
  prepared->outer_radius_squared = outer_radius * outer_radius;
  prepared->planes = SurfacePlanes(ordered_surface, cell_size, tolerances);
  prepared->interior_radius_squared = InteriorRadiusSquared(
      center, surface_lower, surface_upper, prepared->planes);
  prepared->triangles.reserve(ordered_surface.size());
  for (SurfaceTriangle const* face : ordered_surface) {
    prepared->triangles.push_back(face->geometry);
  }
  prepared->cell_volume = cell_size[0] * cell_size[1] * cell_size[2];
  m_data = std::move(prepared);
}

PreparedConvexSurface::~PreparedConvexSurface() = default;

std::vector<FluidCell>
PreparedConvexSurface::BuildCells(CellRegion const& region) const {
  if (!m_data) {
    return {};
  }
  Data const& prepared = *m_data;
  if (region.cell_size != prepared.cell_size) {
    throw std::invalid_argument(
        "Prepared convex surface and cell region need the same cell size.");
  }
  std::array<int, 3> lower{};
  std::array<int, 3> upper{};
  for (int d = 0; d < 3; ++d) {
    double const first =
        std::floor((prepared.surface_lower[d] - region.domain_lower[d]) /
                   region.cell_size[d]);
    double const last =
        std::floor((prepared.surface_upper[d] - region.domain_lower[d]) /
                   region.cell_size[d]);
    if (last < region.lower[d] || first > region.upper[d]) {
      return {};
    }
    lower[d] = static_cast<int>(std::max(first, double(region.lower[d])));
    upper[d] = static_cast<int>(std::min(last, double(region.upper[d])));
  }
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
        VoxelLocation const location =
            ClearlyInside(voxel, prepared.center,
                          prepared.interior_radius_squared)
                ? VoxelLocation::Inside
            : ClearlyOutside(voxel, prepared.center,
                             prepared.outer_radius_squared)
                ? VoxelLocation::Outside
                : LocateVoxel(voxel, prepared.planes);
        if (location == VoxelLocation::Outside) {
          continue;
        }
        if (location == VoxelLocation::Inside) {
          cells.push_back({index, 0.0, {}});
          continue;
        }
        VolumeMoment const fluid =
            ConvexFluidVoxelMoment(prepared.triangles, voxel);
        if (fluid.volume >
            prepared.cell_volume *
                (1.0 + fluid_volume_guard_ulps *
                           std::numeric_limits<double>::epsilon())) {
          throw std::runtime_error(
              "Fluid volume exceeds its cut-cell voxel volume.");
        }
        // Preserve the existing geometric resolution at both volume extremes.
        if (prepared.cell_volume - fluid.volume <=
            prepared.tolerances.fluid_zero_fraction * prepared.cell_volume) {
          continue;
        }
        if (fluid.volume <=
            prepared.tolerances.fluid_zero_fraction * prepared.cell_volume) {
          cells.push_back({index, 0.0, {}});
          continue;
        }
        cells.push_back({index, fluid.volume, fluid.centroid});
      }
    }
  }
  return cells;
}

} // namespace lbm3d::preprocess
