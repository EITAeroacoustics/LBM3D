#include "SurfaceTriangleIndex.H"

#include <AMReX_BoxArray.H>
#include <AMReX_Geometry.H>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace lbm3d::preprocess {

SurfaceTriangleIndex::SurfaceTriangleIndex(
    std::vector<SurfaceTriangle> const& triangles,
    amrex::BoxArray const& grid_boxes, amrex::Geometry const& geometry,
    std::vector<int> const& requested_box_ids)
    : m_requested_box_ids(requested_box_ids) {
  std::sort(m_requested_box_ids.begin(), m_requested_box_ids.end());
  m_requested_box_ids.erase(
      std::unique(m_requested_box_ids.begin(), m_requested_box_ids.end()),
      m_requested_box_ids.end());
  m_by_box.resize(m_requested_box_ids.size());
  if (m_requested_box_ids.empty()) {
    return;
  }
  for (SurfaceTriangle const& triangle : triangles) {
    amrex::IntVect lower;
    amrex::IntVect upper;
    for (int axis = 0; axis < 3; ++axis) {
      double minimum = triangle.geometry.vertices[0][axis];
      double maximum = minimum;
      for (Point3 const& vertex : triangle.geometry.vertices) {
        minimum = std::min(minimum, vertex[axis]);
        maximum = std::max(maximum, vertex[axis]);
      }
      lower[axis] = static_cast<int>(std::floor(
          (minimum - geometry.ProbLo(axis)) / geometry.CellSize(axis)));
      upper[axis] = static_cast<int>(std::floor(
          (maximum - geometry.ProbLo(axis)) / geometry.CellSize(axis)));
    }
    for (auto const& overlap :
         grid_boxes.intersections(amrex::Box(lower, upper))) {
      auto const requested =
          std::lower_bound(m_requested_box_ids.begin(),
                           m_requested_box_ids.end(), overlap.first);
      if (requested != m_requested_box_ids.end() &&
          *requested == overlap.first) {
        m_by_box[requested - m_requested_box_ids.begin()].push_back(&triangle);
      }
    }
  }
}

std::vector<SurfaceTriangle const*> const&
SurfaceTriangleIndex::ForBox(int box_id) const {
  auto const requested = std::lower_bound(m_requested_box_ids.begin(),
                                          m_requested_box_ids.end(), box_id);
  if (requested == m_requested_box_ids.end() || *requested != box_id) {
    throw std::out_of_range("Surface triangle index did not request this box.");
  }
  return m_by_box[requested - m_requested_box_ids.begin()];
}

} // namespace lbm3d::preprocess
