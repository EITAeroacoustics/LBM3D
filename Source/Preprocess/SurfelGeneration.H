#ifndef LBM3D_PREPROCESS_SURFEL_GENERATION_H_
#define LBM3D_PREPROCESS_SURFEL_GENERATION_H_

#include "SurfelGeometry.H"

#include <array>
#include <cstdint>
#include <vector>

namespace lbm3d::preprocess {

struct CellRegion {
  std::array<int, 3> lower;
  std::array<int, 3> upper;
  Point3 domain_lower;
  Point3 cell_size;
};

struct SurfelRecord {
  std::uint64_t triangle_id;
  std::array<int, 3> cell;
  ClippedSurfel geometry;
};

struct SurfaceBounds {
  Point3 lower;
  Point3 upper;
};

// Require a finite, nondegenerate, consistently outward-oriented closed mesh.
void ValidateClosedSurface(std::vector<SurfaceTriangle> const& triangles);

// Cheap conservative cull for blocks before clipping any triangles. The
// surface must already have passed ValidateClosedSurface.
SurfaceBounds
ComputeSurfaceBounds(std::vector<SurfaceTriangle> const& triangles);
bool SurfaceMayOverlapRegion(SurfaceBounds const& bounds,
                             CellRegion const& region);

// Generate only the surfels owned by this valid-cell region. The pair
// (triangle_id, cell) identifies a surfel regardless of MPI rank mapping.
std::vector<SurfelRecord>
BuildLocalSurfels(std::vector<SurfaceTriangle> const& triangles,
                  CellRegion const& region,
                  SurfelTolerances const& tolerances = {});

} // namespace lbm3d::preprocess

#endif
