#ifndef LBM3D_AA_WORK_PLAN_H_
#define LBM3D_AA_WORK_PLAN_H_

#include <AMReX_Box.H>
#include <AMReX_GpuContainers.H>

#include "SpongeForceMask.H"

#include <array>
#include <vector>

namespace lbm3d::detail {

inline constexpr int aa_group_size = 128;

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

struct AAWorkPlan {
  // Validated once at initialization; both AA planning paths reuse it.
  std::vector<std::vector<LocalSpongePatch>> sponge_patches;
  amrex::Gpu::DeviceVector<int> force_mask_offsets;
  amrex::Gpu::DeviceVector<SpongeForcePatch> force_mask_patches;
  amrex::Gpu::DeviceVector<AACellGroup> all_cells;
  amrex::Gpu::DeviceVector<AACellGroup> all_sponge_cells;
  bool all_cells_built = false;
  std::array<amrex::Gpu::DeviceVector<AACellGroup>, 2> remote_groups;
  std::array<amrex::Gpu::DeviceVector<AACellGroup>, 2> remote_sponge_groups;
  std::array<std::vector<amrex::Gpu::DeviceVector<AACellGroup>>, 2>
      after_groups;
  std::array<std::vector<amrex::Gpu::DeviceVector<AACellGroup>>, 2>
      after_sponge_groups;
  bool region_groups_built = false;
};

} // namespace lbm3d::detail

#endif
