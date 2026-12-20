#ifndef LBM3D_AA_WORK_PLAN_H_
#define LBM3D_AA_WORK_PLAN_H_

#include <AMReX_Box.H>
#include <AMReX_GpuContainers.H>

#include "SpongeForceMask.H"

#include <array>
#include <vector>

namespace lbm3d::detail {

inline constexpr int aa_group_size = 128;
inline constexpr int aa_regular_box_cells = 512 * aa_group_size;

// One GPU thread group in a local FAB. Full-box and Halo dependency groups
// are constructed once for the active AA path.
struct AACellGroup {
  int local_box;
  int first_cell;
  int cell_count;
  int lo_x;
  int lo_y;
  int lo_z;
  int nx;
  int ny;
  int strength_box = -1;
};

struct LocalSpongePatch {
  amrex::Box cells;
  int strength_box;
};

struct AABoxRegion {
  int global_box;
  amrex::Box cells;
};

// One collision launch list per dependency phase and stream.
struct AAWorkBatch {
  std::vector<AABoxRegion> regular_boxes;
  amrex::Gpu::DeviceVector<AACellGroup> regular;
  amrex::Gpu::DeviceVector<AACellGroup> absorbed;
};

struct AAWorkPlan {
  // Validated once at initialization; both AA planning paths reuse it.
  std::vector<std::vector<LocalSpongePatch>> sponge_patches;
  amrex::Gpu::DeviceVector<int> force_mask_offsets;
  amrex::Gpu::DeviceVector<SpongeForcePatch> force_mask_patches;
  AAWorkBatch all_cells;
  bool fuse_small_boxes = false;
  bool all_cells_built = false;
  std::array<AAWorkBatch, 2> remote;
  std::array<std::vector<AAWorkBatch>, 2> interior;
};

} // namespace lbm3d::detail

#endif
