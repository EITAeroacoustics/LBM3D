#ifndef LBM3D_JOINT_SURFACE_PLAN_H_
#define LBM3D_JOINT_SURFACE_PLAN_H_
#include <ArchiveDriver.H>
#include <CaseRegion.H>
#include <SurfaceData.H>
#include <SurfelData.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <map>
#include <memory>
#include <functional>
#include <cstdint>
#include <string>
#include <vector>
#include <MultiRegionDriver.H>

namespace lbm3d::surface {
// One body and one independently partitioned source grid per region.
// All ranks must agree on geometry, box order and owners within a plan.
// Use signed grid indices in the region domain. Supply each fluid cell
// at most once in its owning box. Each facet has 3 to 12 finite vertices
// wound to give positive projected area along its outward unit normal.
// valid excludes padding regardless of EB cuts and must handle support
// cells owned by other ranks without collective calls. A false result or
// an exception rejects the plan on all ranks.
struct RegionGrid {
  CaseRegion region;
  amrex::Geometry geometry;
  amrex::BoxArray boxes;
  amrex::DistributionMapping mapping;
  int subdivisions;
  std::function<bool(amrex::IntVect const&)> valid;
  std::vector<SurfelBoxData> fluid, facets;
};
// Borrowed only for the duration of Sample. The owner has already applied
// its force correction. No distribution, halo or integration state is shared.
// Each local FAB must be allocated and GPU-readable. The four components,
// including ghosts, must not overlap storage borrowed by another region.
struct RegionMoments {
  int id, level, step;
  double dt, time, angle;
  VelocityFrame velocity;
  std::uint64_t state;
  amrex::MultiFab const* data;
};
// Issued by the owner after validating all records, including the background.
struct JointState {
  std::uint64_t package;
  int step;
  std::map<int, std::uint64_t> domains;
  // Identity of the complete joint metadata (clock, model and state set).
  std::uint64_t manifest = 0;
};
// Read the completion marker before configuring any level. The package
// identity must cover the numerical model and every region's grid and motion.
class JointRestart {
  std::string directory;
  JointState state;
  case_io::Driver storage = case_io::Driver::Mpio;
  std::string extension;

public:
  JointRestart(std::string path, std::uint64_t package,
               std::vector<int> const& ids);
  JointState const& State() const { return state; }
  case_io::Driver StorageDriver() const { return storage; }
  std::string const& Extension() const { return extension; }
  void Configure(int id, CaseDefinition& definition) const;
};
class JointSurfacePlan {
  struct Wall;
  std::vector<std::unique_ptr<Wall>> walls;
  WallTransfer transfer;
  std::vector<RowView> rows;
  std::unique_ptr<Receiver> sink;
  double dt;
  SamplingWindow window;
  JointState current;
  std::string saved;

public:
  // Initial step zero needs no history. On restart, pass precisely the
  // committed joint state and its checkpoint extension, independent of ranks.
  JointSurfacePlan(std::string path, SamplingWindow schedule, double coarse_dt,
                   std::vector<RegionGrid> grids, JointState initial,
                   std::string const& record = {});
  ~JointSurfacePlan();
  JointSurfacePlan(JointSurfacePlan const&) = delete;
  JointSurfacePlan& operator=(JointSurfacePlan const&) = delete;
  // Collective, including ranks with no local boxes.
  void Sample(JointState const&, std::vector<RegionMoments> const&);
  std::string Checkpoint();
  // Call once per completed step inside MultiRegionDriver::Advance publish.
  // Sample only on due steps. A nonempty path also requests a checkpoint
  // and a physical state check of every domain before recording the step.
  void Publish(MultiRegionDriver const&, std::string const& path = {});
  void Finish();
};
} // namespace lbm3d::surface
#endif
