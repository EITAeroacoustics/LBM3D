#include "SurfelFluidCells.H"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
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

bool MayContainSolid(VoxelBox const& box, std::vector<Plane> const& planes,
                     std::vector<std::size_t> const& candidates,
                     std::vector<std::size_t>& active, bool leaf) {
  for (std::size_t const index : candidates) {
    Plane const& plane = planes[index];
    Point3 minimum{};
    Point3 maximum{};
    for (int d = 0; d < 3; ++d) {
      minimum[d] = plane.normal[d] >= 0.0 ? box.lower[d] : box.upper[d];
      maximum[d] = plane.normal[d] >= 0.0 ? box.upper[d] : box.lower[d];
    }
    double guard = 0.0;
    if (!leaf) {
      double magnitude = std::abs(plane.offset);
      for (int d = 0; d < 3; ++d) {
        magnitude += std::abs(plane.normal[d]) *
                     std::max(std::abs(box.lower[d]), std::abs(box.upper[d]));
      }
      guard = box_plane_guard_ulps * std::numeric_limits<double>::epsilon() *
              magnitude;
    }
    if (Dot(plane.normal, minimum) - plane.offset > plane.tolerance + guard) {
      return false;
    }
    if (Dot(plane.normal, maximum) - plane.offset > -plane.tolerance - guard) {
      active.push_back(index);
    }
  }
  return true;
}

} // namespace

struct PreparedConvexSurface::Data {
  Point3 surface_lower{};
  Point3 surface_upper{};
  Point3 cell_size{};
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
  prepared->planes = SurfacePlanes(ordered_surface, cell_size, tolerances);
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
  std::vector<std::size_t> all_planes(prepared.planes.size());
  std::iota(all_planes.begin(), all_planes.end(), 0);
  // A plane that contains a whole box cannot affect any descendant box.
  // Subdivide only boxes that still intersect the convex surface.
  auto visit = [&](auto&& self, std::array<int, 3> const& box_lower,
                   std::array<int, 3> const& box_upper,
                   std::vector<std::size_t> const& candidates) -> void {
    bool const leaf = box_lower == box_upper;
    VoxelBox box;
    for (int d = 0; d < 3; ++d) {
      box.lower[d] =
          region.domain_lower[d] + box_lower[d] * region.cell_size[d];
      box.upper[d] = leaf ? box.lower[d] + region.cell_size[d]
                          : region.domain_lower[d] +
                                (box_upper[d] + 1) * region.cell_size[d];
    }
    std::vector<std::size_t> active;
    if (!MayContainSolid(box, prepared.planes, candidates, active, leaf)) {
      return;
    }
    if (active.empty()) {
      for (int k = box_lower[2]; k <= box_upper[2]; ++k) {
        for (int j = box_lower[1]; j <= box_upper[1]; ++j) {
          for (int i = box_lower[0]; i <= box_upper[0]; ++i) {
            cells.push_back({{i, j, k}, 0.0, {}});
          }
        }
      }
      return;
    }
    if (leaf) {
      VolumeMoment const fluid =
          ConvexFluidVoxelMoment(prepared.triangles, box);
      if (fluid.volume >
          prepared.cell_volume *
              (1.0 + fluid_volume_guard_ulps *
                         std::numeric_limits<double>::epsilon())) {
        throw std::runtime_error(
            "Fluid volume exceeds its cut-cell voxel volume.");
      }
      if (prepared.cell_volume - fluid.volume <=
          prepared.tolerances.fluid_zero_fraction * prepared.cell_volume) {
        return;
      }
      if (fluid.volume <=
          prepared.tolerances.fluid_zero_fraction * prepared.cell_volume) {
        cells.push_back({box_lower, 0.0, {}});
        return;
      }
      cells.push_back({box_lower, fluid.volume, fluid.centroid});
      return;
    }
    int axis = 0;
    for (int d = 1; d < 3; ++d) {
      if (box_upper[d] - box_lower[d] > box_upper[axis] - box_lower[axis]) {
        axis = d;
      }
    }
    std::array<int, 3> left_upper = box_upper;
    std::array<int, 3> right_lower = box_lower;
    left_upper[axis] =
        box_lower[axis] + (box_upper[axis] - box_lower[axis]) / 2;
    right_lower[axis] = left_upper[axis] + 1;
    self(self, box_lower, left_upper, active);
    self(self, right_lower, box_upper, active);
  };
  visit(visit, lower, upper, all_planes);
  std::sort(cells.begin(), cells.end(),
            [](FluidCell const& a, FluidCell const& b) {
              return std::array<int, 3>{a.cell[2], a.cell[1], a.cell[0]} <
                     std::array<int, 3>{b.cell[2], b.cell[1], b.cell[0]};
            });
  return cells;
}

} // namespace lbm3d::preprocess
