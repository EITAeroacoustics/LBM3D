#ifndef LBM3D_CENTROID_BUDGET_H_
#define LBM3D_CENTROID_BUDGET_H_
#include <cstddef>
#include <optional>

namespace lbm3d {
struct SurfaceSamplingPlan;

// One rank-local allowance per run. Serial observers charge their static
// tables once, in first-use order. Plans own storage until publication.
class CentroidBudget {
public:
  CentroidBudget() = default;
  CentroidBudget(CentroidBudget const&) = delete;
  CentroidBudget& operator=(CentroidBudget const&) = delete;
  // Keep mandatory FW-H workspace out of the shared cache allowance,
  // including when the native writer requests tables before the wall frame.
  void ProtectFrame(std::size_t pending) { frame_bytes = pending; }
  // Return newly resident logical bytes. Other blocks keep host storage.
  std::size_t Cache(SurfaceSamplingPlan& plan);

private:
  std::optional<std::size_t> remaining;
  std::size_t frame_bytes = 0;
};
} // namespace lbm3d
#endif
