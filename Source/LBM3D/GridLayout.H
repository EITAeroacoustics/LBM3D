#ifndef LBM3D_GRID_LAYOUT_H_
#define LBM3D_GRID_LAYOUT_H_

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>

namespace lbm3d {

// Case grid boxes and their chosen ownership for this solver run.
struct GridLayout {
  amrex::BoxArray boxes;
  amrex::DistributionMapping mapping;
  // False only for a refined patch whose cells cover part of the level domain.
  bool covers_domain = true;
};

} // namespace lbm3d

#endif
