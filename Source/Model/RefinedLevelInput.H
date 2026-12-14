#ifndef LBM3D_REFINED_LEVEL_INPUT_H_
#define LBM3D_REFINED_LEVEL_INPUT_H_

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>

namespace lbm3d {

// A child level's temporary preprocessing layout. Dense levels fill
// coarse_region; sparse Surfel levels use their bounding box. The mapping
// assigns write work and is not stored for the solver run.
struct RefinedLevelInput {
  amrex::Box coarse_region;
  amrex::BoxArray boxes;
  amrex::DistributionMapping mapping;
};

} // namespace lbm3d

#endif
