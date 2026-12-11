#ifndef LBM3D_PREPROCESS_SURFACE_TRIANGLE_INDEX_H_
#define LBM3D_PREPROCESS_SURFACE_TRIANGLE_INDEX_H_

#include "SurfelTypes.H"

#include <vector>

namespace amrex {
class BoxArray;
class Geometry;
} // namespace amrex

namespace lbm3d::preprocess {

// Keep only triangles whose cell-space bounds touch each requested grid box.
// The input triangles must outlive this index. Each box preserves input order.
class SurfaceTriangleIndex {
public:
  SurfaceTriangleIndex(std::vector<SurfaceTriangle> const& triangles,
                       amrex::BoxArray const& grid_boxes,
                       amrex::Geometry const& geometry,
                       std::vector<int> const& requested_box_ids);

  // The box must have been included in requested_box_ids.
  std::vector<SurfaceTriangle const*> const& ForBox(int box_id) const;

private:
  std::vector<int> m_requested_box_ids;
  std::vector<std::vector<SurfaceTriangle const*>> m_by_box;
};

} // namespace lbm3d::preprocess

#endif
