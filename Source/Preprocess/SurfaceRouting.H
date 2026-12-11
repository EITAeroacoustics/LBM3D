#ifndef LBM3D_PREPROCESS_SURFACE_ROUTING_H_
#define LBM3D_PREPROCESS_SURFACE_ROUTING_H_

#include "SurfelTypes.H"
#include "SurfelTolerances.H"

#include <vector>

namespace amrex {
class BoxArray;
class DistributionMapping;
class Geometry;
} // namespace amrex

namespace lbm3d::preprocess {

struct StlShard;

struct SurfaceRoutingLevel {
  amrex::BoxArray const* boxes;
  amrex::DistributionMapping const* mapping;
  amrex::Geometry const* geometry;
  amrex::BoxArray const* covered_by_child = nullptr;
};

bool SurfaceCoveredByChild(SurfaceBounds const& surface_bounds,
                           amrex::Geometry const& geometry,
                           amrex::BoxArray const& covered_by_child);

// Send each locally read triangle to ranks owning a box intersecting its
// cell-space bounding box. A guard includes neighboring cells needed by
// surface construction; duplicate destinations across levels are removed.
std::vector<SurfaceTriangle>
RouteSurfaceTriangles(std::vector<SurfaceTriangle> const& local_shard,
                      std::vector<SurfaceRoutingLevel> const& levels,
                      int guard_cells = 1);

// A triangle's supporting halfspace may clip a voxel even when the triangle
// itself does not touch it. Route every plane that can affect an owned box.
// The result is sorted by global triangle ID for deterministic clipping.
std::vector<SurfaceTriangle>
RouteInfluentialPlanes(std::vector<SurfaceTriangle> const& local_shard,
                       std::vector<SurfaceRoutingLevel> const& levels,
                       SurfaceBounds const& surface_bounds,
                       SurfelTolerances const& tolerances = {});

class RoutedSurface {
public:
  RoutedSurface(std::vector<SurfaceTriangle> triangles, SurfaceBounds bounds);

  std::vector<SurfaceTriangle> const& Triangles() const { return m_triangles; }
  SurfaceBounds const& Bounds() const { return m_bounds; }

private:
  std::vector<SurfaceTriangle> m_triangles;
  SurfaceBounds m_bounds;
};

RoutedSurface
BuildRoutedConvexSurface(StlShard shard,
                         std::vector<SurfaceRoutingLevel> const& levels,
                         SurfelTolerances const& tolerances = {});

// Validate a closed single-body STL and route only nearby facets. The
// nonconvex cut-cell and reflection paths are not yet production-ready.
RoutedSurface
BuildRoutedClosedSurface(StlShard shard,
                         std::vector<SurfaceRoutingLevel> const& levels);

} // namespace lbm3d::preprocess

#endif
