#ifndef LBM3D_SURFACE_PLAN_H_
#define LBM3D_SURFACE_PLAN_H_
#include <vector>
#include <string>
namespace amrex {
class Geometry;
}
namespace lbm3d {
struct PreparedDiagnostics;
struct LoadedCasePackage;
struct GridLayout;
class CheckpointPlan;
class MultiRegionDriver;
// Fixed at preflight. A zero-step restart verifies the authorized prefix
// without creating an output stream.
struct SurfaceRun {
  bool enabled = false;
  bool verify_only = false;
  int stop = 0;
};
void AttachSurfaces(PreparedDiagnostics&, std::string const&,
                    LoadedCasePackage const&,
                    std::vector<amrex::Geometry> const&,
                    std::vector<GridLayout> const&, CheckpointPlan&, SurfaceRun,
                    MultiRegionDriver const* regions = nullptr);
} // namespace lbm3d
#endif
