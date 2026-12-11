#ifndef LBM3D_PREPROCESS_NONCONVEX_VOXEL_PARTITION_H_
#define LBM3D_PREPROCESS_NONCONVEX_VOXEL_PARTITION_H_

#include "SurfelGeometry.H"

#include <memory>
#include <vector>

namespace lbm3d::preprocess {

struct VoxelMaterialMoments {
  VolumeMoment solid;
  VolumeMoment fluid;
};

// Research-only plane arrangement of the locally clipped facets. Each
// convex subcell can be classified by one point; adjacent fluid subcells form
// one component only when they share a finite-area face. Building this object
// is separate from collective distributed point location.
class NonconvexVoxelPartition {
public:
  NonconvexVoxelPartition(std::vector<Triangle> const& local_triangles,
                          VoxelBox const& voxel,
                          SurfelTolerances const& tolerances = {});
  ~NonconvexVoxelPartition();

  std::vector<Point3> QueryPoints() const;
  // states correspond to QueryPoints (1 solid, 0 fluid). Rejects more than
  // one fluid component because one LBM cell cannot encode them separately.
  VoxelMaterialMoments Evaluate(std::vector<char> const& states) const;
  // Return the convex fluid pieces after the same connectivity check. This
  // research interface is used to construct first-hit support volumes.
  std::vector<ConvexPolyhedron>
  FluidSubcells(std::vector<char> const& states) const;

private:
  struct Data;
  std::unique_ptr<Data> m_data;
};

} // namespace lbm3d::preprocess

#endif
