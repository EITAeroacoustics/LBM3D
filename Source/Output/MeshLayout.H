#ifndef LBM3D_MESH_LAYOUT_H_
#define LBM3D_MESH_LAYOUT_H_
#include <cstdint>
namespace lbm3d {
inline constexpr std::int64_t mesh_array_capacity = 131072;
// One writer owns this layout for one fixed partition and series segment.
// Only the row ranges survive the first frame, never the vertex dictionary.
struct MeshRows {
  std::int64_t local = 0, offset = 0, total = 0, maximum = 0;
};
// Collective numbering for one fixed set of rows, including empty owners.
MeshRows NumberMeshRows(std::int64_t local);
struct MeshLayout {
  MeshRows points, connectivity, faces;
};
} // namespace lbm3d
#endif
