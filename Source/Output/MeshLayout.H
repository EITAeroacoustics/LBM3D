#ifndef LBM3D_MESH_LAYOUT_H_
#define LBM3D_MESH_LAYOUT_H_
#include <StagedTextFile.H>
#include <cstdint>
namespace lbm3d {
// One writer owns this layout for one fixed partition and series segment.
// Retain the row ranges and private index identity, never the vertex
// dictionary.
struct MeshRows {
  std::int64_t local = 0, offset = 0, total = 0, maximum = 0;
};
struct MeshLayout {
  MeshRows points, connectivity, faces;
  StagedTextFile::Snapshot index{};
};
} // namespace lbm3d
#endif
