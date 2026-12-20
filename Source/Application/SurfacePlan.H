#ifndef LBM3D_SURFACE_PLAN_H_
#define LBM3D_SURFACE_PLAN_H_
#include <vector>
#include <string>
namespace lbm3d {
struct PreparedDiagnostics;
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
std::vector<PlacementHint> SurfacePlacement(LoadedCasePackage const&,
                                            int level);

// Fixed at preflight. A zero-step restart verifies the authorized prefix
// without creating an output stream.
struct SurfaceRun {
  bool enabled = false;
  bool verify_only = false;
  int stop = 0;
  bool report_storage = false;
  bool exclusive_archive = false;
};
void AttachSurfaces(PreparedDiagnostics&, std::string const&,
                    LoadedCasePackage const&, std::vector<PointLevel> const&,
                    CheckpointPlan&, SurfaceRun,
                    MultiRegionDriver const* regions = nullptr);
} // namespace lbm3d
#endif
