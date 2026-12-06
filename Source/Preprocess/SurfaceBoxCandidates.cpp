#include "SurfaceBoxCandidates.H"

#include <AMReX_IntVect.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_map>

namespace lbm3d::preprocess {

std::vector<std::vector<std::size_t>> BuildSurfaceBoxCandidates(
    std::vector<SurfaceTriangle> const& triangles, amrex::BoxArray const& boxes,
    amrex::Geometry const& geometry, std::vector<int> const& owned_boxes) {
  std::vector<std::vector<std::size_t>> candidates(owned_boxes.size());
  if (owned_boxes.empty()) {
    return candidates;
  }
  std::unordered_map<int, std::size_t> owned_position;
  owned_position.reserve(owned_boxes.size());
  for (std::size_t position = 0; position < owned_boxes.size(); ++position) {
    owned_position.emplace(owned_boxes[position], position);
  }
  amrex::Box const bounds = boxes.minimalBox();
  for (std::size_t index = 0; index < triangles.size(); ++index) {
    SurfaceTriangle const& triangle = triangles[index];
    std::array<int, 3> lower{};
    std::array<int, 3> upper{};
    bool overlaps = true;
    for (int d = 0; d < 3; ++d) {
      double minimum = triangle.geometry.vertices[0][d];
      double maximum = minimum;
      for (Point3 const& vertex : triangle.geometry.vertices) {
        minimum = std::min(minimum, vertex[d]);
        maximum = std::max(maximum, vertex[d]);
      }
      double const first =
          std::floor((minimum - geometry.ProbLo(d)) / geometry.CellSize(d));
      double const last =
          std::floor((maximum - geometry.ProbLo(d)) / geometry.CellSize(d));
      if (last < bounds.smallEnd(d) || first > bounds.bigEnd(d)) {
        overlaps = false;
        break;
      }
      lower[d] = static_cast<int>(std::max(first, double(bounds.smallEnd(d))));
      upper[d] = static_cast<int>(std::min(last, double(bounds.bigEnd(d))));
    }
    if (!overlaps) {
      continue;
    }
    amrex::Box const triangle_box(
        amrex::IntVect(AMREX_D_DECL(lower[0], lower[1], lower[2])),
        amrex::IntVect(AMREX_D_DECL(upper[0], upper[1], upper[2])));
    for (auto const& intersection : boxes.intersections(triangle_box)) {
      auto const found = owned_position.find(intersection.first);
      if (found != owned_position.end()) {
        candidates[found->second].push_back(index);
      }
    }
  }
  return candidates;
}

} // namespace lbm3d::preprocess
