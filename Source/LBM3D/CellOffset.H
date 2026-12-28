#ifndef LBM3D_CELL_OFFSET_H_
#define LBM3D_CELL_OFFSET_H_

#include <AMReX_Dim3.H>
#include <AMReX_Extension.H>
#include <AMReX_GpuQualifiers.H>
#include <type_traits>

namespace lbm3d::detail {

// AA groups and Halo tags already store the origin and strides. Preserve
// their distinct unsigned offset widths and avoid a per-group BoxIndexer.
template <typename Offset>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE constexpr amrex::Dim3
CellFromOffset(Offset cell, amrex::Dim3 lo, int nx, int ny) noexcept {
  static_assert(std::is_unsigned_v<Offset>);
  Offset const row = cell / Offset(nx);
  Offset const plane = row / Offset(ny);
  return {lo.x + int(cell - row * nx), lo.y + int(row - plane * ny),
          lo.z + int(plane)};
}

} // namespace lbm3d::detail
#endif
