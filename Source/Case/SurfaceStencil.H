#ifndef LBM3D_SURFACE_STENCIL_H_
#define LBM3D_SURFACE_STENCIL_H_
#include <AMReX_Box.H>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <variant>
#include <vector>

namespace lbm3d {
inline constexpr int surface_ghost_cells = 3;

// Zero means the shell cannot be indexed. Check before grow() or numPts():
// iteration also needs the exclusive upper endpoint to fit in an int.
inline int SurfacePatchCells(amrex::Box const& box) {
  if (!box.ok() || !box.ixType().cellCentered())
    return 0;
  constexpr int limit = std::numeric_limits<int>::max();
  int cells = 1;
  for (int d = 0; d < 3; ++d) {
    auto const lo = std::int64_t(box.smallEnd(d)) - surface_ghost_cells;
    auto const end = std::int64_t(box.bigEnd(d)) + surface_ghost_cells + 1;
    if (lo < std::numeric_limits<int>::min() || end > limit ||
        end - lo > limit / cells)
      return 0;
    cells *= static_cast<int>(end - lo);
  }
  return cells;
}

// AMReX shell offsets start at zero, so 65,536 cells still fit.
inline constexpr bool NarrowSurfaceOffsets(int cells) {
  return cells > 0 && cells - 1 <= std::numeric_limits<std::uint16_t>::max();
}

// Rows follow facet order. Offsets are relative to the grown global box,
// independent of the process owning that box.
struct SurfaceStencil {
  std::vector<std::size_t> starts{0};
  // Native precomputation and decoding select once per block. Runtime
  // reconstruction always uses int.
  std::variant<std::vector<int>, std::vector<std::uint16_t>> offsets;
  std::vector<double> weights;
};
} // namespace lbm3d
#endif
