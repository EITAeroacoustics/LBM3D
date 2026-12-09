#ifndef LBM3D_SPONGE_LAYOUT_H_
#define LBM3D_SPONGE_LAYOUT_H_

#include <AMReX_BoxArray.H>

#include <vector>

namespace lbm3d {

// Sparse boxes and their containing distribution-box indices on one level.
struct SpongeLayout {
  amrex::BoxArray boxes;
  std::vector<int> parent_boxes;
};

} // namespace lbm3d

#endif
