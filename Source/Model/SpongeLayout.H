#ifndef LBM3D_SPONGE_LAYOUT_H_
#define LBM3D_SPONGE_LAYOUT_H_

#include <AMReX_BoxArray.H>

#include <vector>

namespace lbm3d {

// Sparse level-0 boxes and the containing base-box index for each one.
struct SpongeLayout {
  amrex::BoxArray boxes;
  std::vector<int> parent_boxes;
};

} // namespace lbm3d

#endif
