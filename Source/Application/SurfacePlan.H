#ifndef LBM3D_SURFACE_PLAN_H_
#define LBM3D_SURFACE_PLAN_H_
#include <vector>
#include <memory>
#include <string>
namespace lbm3d {
struct PreparedDiagnostics;
struct SurfaceSamplingPlan;
struct LoadedCasePackage;
struct PointLevel;
class CheckpointPlan;
class MultiRegionDriver;
// Sampling work expressed in panel equivalents. Root-only planning hint,
// independent of the final distribution. Never replaces support validation.
struct PlacementHint {
  int box, rank;
  double rows;
};
using SurfaceHints = std::vector<std::vector<PlacementHint>>;
SurfaceHints SurfacePlacement(LoadedCasePackage const&);

// Fixed at preflight. A zero-step restart verifies the authorized prefix
// without creating an output stream.
struct SurfaceRun {
  bool enabled = false;
  bool verify_only = false;
  int stop = 0;
  bool known_end = false;
  bool report_storage = false;
  bool exclusive_archive = false;
  // Same-partition native series receives the fixed single-wall plan,
  // or only its original unfiltered facets when supports differ.
  std::shared_ptr<SurfaceSamplingPlan>* native = nullptr;
};
void AttachSurfaces(PreparedDiagnostics&, std::string const&,
                    LoadedCasePackage const&, std::vector<PointLevel> const&,
                    CheckpointPlan&, SurfaceRun,
                    MultiRegionDriver const* regions = nullptr);
} // namespace lbm3d
#endif
