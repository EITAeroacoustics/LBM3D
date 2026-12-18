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
void AttachSurfaces(PreparedDiagnostics&, std::string const&,
                    LoadedCasePackage const&,
                    std::vector<amrex::Geometry> const&,
                    std::vector<GridLayout> const&, CheckpointPlan&, bool,
                    bool);
} // namespace lbm3d
#endif
