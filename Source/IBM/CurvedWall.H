#ifndef LBM3D_IBM_CURVED_WALL_H_
#define LBM3D_IBM_CURVED_WALL_H_

#include "PostCollisionCellSampler.H"
#include "ReflectedSampleIndex.H"
#include "WallVelocityPlan.H"
#include "WallReturn.H"
#include <memory>
#include <EbTransportData.H>
#include <SurfelData.H>
#include <AMReX_Geometry.H>

namespace lbm3d::ibm::detail {

// Stationary EB2 wall-function closure on V24 cut cells. The transport rows
// already own all 18 moving successors of every partially filled cell.
// The rest slot is local on both AA phases and has no transport row.
using FaceMasks = std::map<case_io::CellIndex, int>;
bool Reachable(case_io::CellIndex const& c, case_io::CellIndex const& target,
               FaceMasks const& faces);
class CurvedWall {
public:
  struct Job {
    case_io::CellIndex cell;
    case_io::Point3 normal;
    double distance; // in lattice units
    int grid, sample;
    int donor = -1;
    double sample_distance = 0;
  };

  CurvedWall(std::vector<case_io::EbBlock> const& blocks,
             std::vector<SurfelBoxData> const& fluid,
             amrex::Geometry const& geometry);
  std::vector<Job> const& Sites() const { return sites; }
  // Analytic fixtures can isolate individual operations. Production always
  // enables both options and starts covered cells at rest.
#if LBM_ENABLE_TEST_HOOKS
  void TestControls(bool filter, bool isolation) {
    filter_shear = filter;
    isolate = isolation;
  }
#endif
  bool Isolated() const { return isolate; }
  void SelectOuter(std::vector<case_io::EbBlock> const& blocks,
                   std::vector<SurfelBoxData> const& fluid,
                   amrex::BoxArray const& boxes,
                   amrex::DistributionMapping const& mapping, double h,
                   EbWallParameters parameters);
  WallVelocityPlan* Outer() const { return outer.get(); }
  WallReturn* Return() const { return response.get(); }
  double const* Velocities() const { return observed; }
  void Bind(DistributionFab const& state, ReflectedSampleIndex const& samples);
  void Collide(PhysicalPopulationReader const& reader, double tau,
               PostCollisionCellValues* samples);
  void WriteRest(DistributionFab& next);
  void AddStorage(ReflectedStorage& bytes) const;

private:
  std::unique_ptr<WallVelocityPlan> outer;
  std::unique_ptr<WallReturn> response;
  double const* observed = nullptr;
  bool isolate = true, filter_shear = true;
  std::vector<Job> sites;
  lbm3d::detail::BoundaryPlan<Job> jobs;
  DistributionFab const* field = nullptr;
  PostCollisionCellValues const* prepared = nullptr;
};

} // namespace lbm3d::ibm::detail
#endif
