#ifndef LBM3D_PREPROCESS_REFLECTED_MOMENTS_H_
#define LBM3D_PREPROCESS_REFLECTED_MOMENTS_H_

#include "SurfelTolerances.H"

#include <vector>

namespace lbm3d::preprocess {

struct ReflectedMomentJob {
  double vertices[9][3]{};
  double centroid[3]{};
  double normal[3]{};
  double source_lower[3]{};
  double cell_size[3]{};
  int direction[3]{};
  int vertex_count = 0;
};

struct ReflectedMomentResult {
  double swept_volume = 0.0;
  double swept_first[3]{};
  double swept_second[6]{};
  double target_volume[9]{};
  double target_centroid[9][3]{};
  int needs_reference = 0;
};

// Results are ordered like the D3Q19 target loops in
// ReflectedTransportFragments.
std::vector<ReflectedMomentResult>
EvaluateReflectedMoments(std::vector<ReflectedMomentJob> const& jobs,
                         SurfelTolerances const& tolerances = {});

} // namespace lbm3d::preprocess

#endif
