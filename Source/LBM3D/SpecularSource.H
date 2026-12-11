#ifndef LBM3D_SPECULAR_SOURCE_H_
#define LBM3D_SPECULAR_SOURCE_H_

#include <AMReX_GpuContainers.H>
#include <AMReX_GpuQualifiers.H>

namespace lbm3d::detail {

struct SpecularSourceCell {
  amrex::GpuArray<int, 3> index;
  bool exists;
};

// A specular link keeps its tangential velocity. Its source is therefore
// shifted tangentially from the destination; periodic shifts are valid ghost
// reads, while sources beyond a nonperiodic face belong to another boundary.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE SpecularSourceCell FindSpecularSource(
    amrex::GpuArray<int, 3> destination, amrex::GpuArray<int, 3> velocity,
    int normal_axis, amrex::GpuArray<int, 3> const& domain_lo,
    amrex::GpuArray<int, 3> const& domain_hi,
    amrex::GpuArray<int, 3> const& periodic_axes) noexcept {
  auto source = destination;
  bool exists = true;
  for (int axis = 0; axis < 3; ++axis) {
    if (axis == normal_axis) {
      continue;
    }
    source[axis] -= velocity[axis];
    exists =
        exists && (periodic_axes[axis] || (source[axis] >= domain_lo[axis] &&
                                           source[axis] <= domain_hi[axis]));
  }
  return {source, exists};
}

} // namespace lbm3d::detail

#endif
