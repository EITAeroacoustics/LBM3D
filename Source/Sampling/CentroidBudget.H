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
  // Return newly resident logical bytes. Other blocks keep host storage.
  std::size_t Cache(SurfaceSamplingPlan& plan);

private:
  std::optional<std::size_t> remaining;
};
} // namespace lbm3d
#endif
