#ifndef LBM3D_PREPROCESS_GPU_REFLECTED_MOMENTS_H_
#define LBM3D_PREPROCESS_GPU_REFLECTED_MOMENTS_H_

#include <vector>

namespace lbm3d::preprocess {

struct GpuReflectedMomentJob {
  double vertices[9][3]{};
  double centroid[3]{};
  double normal[3]{};
  double source_lower[3]{};
  double cell_size[3]{};
  int direction[3]{};
  int vertex_count = 0;
};

struct GpuReflectedMomentResult {
  double swept_volume = 0.0;
  double swept_first[3]{};
  double swept_second[6]{};
  double target_volume[9]{};
  double target_centroid[9][3]{};
  int needs_cpu = 0;
};

// Results are ordered like the D3Q19 target loops in
// ReflectedTransportFragments.
std::vector<GpuReflectedMomentResult>
EvaluateGpuReflectedMoments(std::vector<GpuReflectedMomentJob> const& jobs);

} // namespace lbm3d::preprocess

#endif
