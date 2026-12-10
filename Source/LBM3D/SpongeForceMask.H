#ifndef LBM3D_SPONGE_FORCE_MASK_H_
#define LBM3D_SPONGE_FORCE_MASK_H_

#include <AMReX_FabArray.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_REAL.H>

namespace lbm3d {

// A sparse strength patch and its local strength FAB. Patches are grouped by
// their local distribution FAB; offsets select that group's short range.
struct SpongeForcePatch {
  int lo_x;
  int lo_y;
  int lo_z;
  int hi_x;
  int hi_y;
  int hi_z;
  int strength_box;
};

struct SpongeForceMask {
  amrex::MultiArray4<amrex::Real const> strengths;
  int const* offsets = nullptr;
  SpongeForcePatch const* patches = nullptr;

  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool
  Active(int local_box, int i, int j, int k) const noexcept {
    if (offsets == nullptr) {
      return false;
    }
    for (int patch_index = offsets[local_box];
         patch_index < offsets[local_box + 1]; ++patch_index) {
      SpongeForcePatch const& patch = patches[patch_index];
      if (i >= patch.lo_x && i <= patch.hi_x && j >= patch.lo_y &&
          j <= patch.hi_y && k >= patch.lo_z && k <= patch.hi_z) {
        return strengths[patch.strength_box](i, j, k, 0) > 0.0;
      }
    }
    return false;
  }
};

} // namespace lbm3d

#endif
