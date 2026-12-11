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

struct PreparedConvexSurface::Data {
  Point3 surface_lower{};
  Point3 surface_upper{};
  Point3 cell_size{};
  double cell_volume = 0.0;
  SurfelTolerances tolerances;
  std::vector<Plane> planes;
  std::vector<SurfaceTriangle const*> ordered_triangles;
};

PreparedConvexSurface::PreparedConvexSurface(
    std::vector<SurfaceTriangle> const& local_planes,
    SurfaceBounds const& global_bounds, Point3 const& cell_size,
    SurfelTolerances const& tolerances) {
  auto prepared = std::make_unique<Data>();
  prepared->surface_lower = global_bounds.lower;
  prepared->surface_upper = global_bounds.upper;
  prepared->cell_size = cell_size;
  prepared->tolerances = tolerances;
  prepared->cell_volume = cell_size[0] * cell_size[1] * cell_size[2];
  prepared->ordered_triangles.reserve(local_planes.size());
  for (SurfaceTriangle const& triangle : local_planes) {
    prepared->ordered_triangles.push_back(&triangle);
  }
  std::sort(prepared->ordered_triangles.begin(),
            prepared->ordered_triangles.end(),
            [](SurfaceTriangle const* a, SurfaceTriangle const* b) {
              return a->id < b->id;
            });
  prepared->planes =
      SurfacePlanes(prepared->ordered_triangles, cell_size, tolerances);
  m_data = std::move(prepared);
}

PreparedConvexSurface::~PreparedConvexSurface() = default;

std::vector<FluidCell>
PreparedConvexSurface::BuildCells(CellRegion const& region) const {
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
        VoxelLocation const location = LocateVoxel(voxel, prepared.planes);
        if (location == VoxelLocation::Outside) {
          continue;
        }
        if (location == VoxelLocation::Inside) {
          cells.push_back({index, 0.0, {}});
          continue;
        }
        VolumeMoment const fluid =
            ConvexFluidVoxelMoment(prepared.ordered_triangles, voxel);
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
