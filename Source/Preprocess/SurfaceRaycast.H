#ifndef LBM3D_PREPROCESS_SURFACE_RAYCAST_H_
#define LBM3D_PREPROCESS_SURFACE_RAYCAST_H_

#include "SurfelTolerances.H"
#include "SurfelTypes.H"

#include <cstdint>
#include <optional>
#include <vector>

namespace lbm3d::preprocess {

struct SurfaceHit {
  std::uint64_t triangle_id;
  double segment_fraction;
  Point3 position;
  Point3 outward_normal;
  bool entering_solid;
};

// Research oracle for a transverse segment through nearby closed-surface
// facets. The candidate list must contain every triangle the segment could
// cross, and its pointers must outlive this call. Returns the first interior
// hit independent of facet order. Endpoint, edge and vertex hits are rejected.
std::optional<SurfaceHit>
FirstSurfaceHit(Point3 const& origin, Point3 const& displacement,
                std::vector<SurfaceTriangle const*> const& nearby_triangles,
                SurfelTolerances const& tolerances = {});

} // namespace lbm3d::preprocess

#endif
