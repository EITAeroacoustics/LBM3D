#ifndef LBM3D_PREPROCESS_SURFEL_PLAN_H_
#define LBM3D_PREPROCESS_SURFEL_PLAN_H_

#include "SurfelGeneration.H"

namespace lbm3d::preprocess {

struct SurfelOverlap {
  std::array<int, 3> source_cell;
  VolumeMoment moment;
};

struct DirectionalSurfel {
  std::uint64_t triangle_id;
  std::array<int, 3> surfel_cell;
  int incoming_direction;
  Point3 centroid;
  Point3 normal;
  double area;
  std::vector<SurfelOverlap> supports;
};

// Build the static gather/scatter support for all incoming D3Q19 directions.
// Raw volumes are retained here; normalization uses the source cell's fluid
// volume when the full transport plan is assembled.
std::vector<DirectionalSurfel>
BuildDirectionalSurfels(std::vector<SurfelRecord> const& surfels,
                        Point3 const& domain_lower, Point3 const& cell_size,
                        SurfelTolerances const& tolerances = {});

} // namespace lbm3d::preprocess

#endif
