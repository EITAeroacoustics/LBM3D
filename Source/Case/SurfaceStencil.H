#ifndef LBM3D_SURFACE_STENCIL_H_
#define LBM3D_SURFACE_STENCIL_H_
#include <cstddef>
#include <cstdint>
#include <variant>
#include <vector>

namespace lbm3d {
// Rows follow facet order. Offsets are relative to the grown global box,
// independent of the process owning that box.
inline constexpr int surface_ghost_cells = 3;
struct SurfaceStencil {
  std::vector<std::size_t> starts{0};
  // Builders use int. Archive readers may narrow the entire block once,
  // after proving that all indices in its grown shell fit.
  std::variant<std::vector<int>, std::vector<std::uint16_t>> offsets;
  std::vector<double> weights;
};
} // namespace lbm3d
#endif
