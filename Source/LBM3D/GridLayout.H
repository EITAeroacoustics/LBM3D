#ifndef LBM3D_GRID_LAYOUT_H_
#define LBM3D_GRID_LAYOUT_H_

#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>

namespace lbm3d {

// Cell-centered case grid boxes and their chosen ownership for this run.
struct GridLayout {
  amrex::BoxArray boxes;
  amrex::DistributionMapping mapping;
  // Direct LBM3D callers may allow a partial level; FixedHierarchyDriver
  // derives this flag from the level index.
  bool covers_domain = true;
};

} // namespace lbm3d

#endif
