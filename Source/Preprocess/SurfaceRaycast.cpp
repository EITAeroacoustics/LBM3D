#include "SurfaceRaycast.H"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace lbm3d::preprocess {
namespace {

Point3 Subtract(Point3 const& a, Point3 const& b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

Point3 Cross(Point3 const& a, Point3 const& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}

double Dot(Point3 const& a, Point3 const& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

double Length(Point3 const& point) { return std::sqrt(Dot(point, point)); }

} // namespace

std::optional<SurfaceHit>
FirstSurfaceHit(Point3 const& origin, Point3 const& displacement,
                std::vector<SurfaceTriangle const*> const& nearby_triangles,
                SurfelTolerances const& tolerances) {
  double const displacement_length = Length(displacement);
  if (!std::isfinite(displacement_length) || displacement_length <= 0.0) {
    throw std::invalid_argument("Surface ray needs a finite nonzero step.");
  }
  double const fraction_guard = std::max(
      tolerances.clipping_fraction,
      reflection_plane_guard_ulps * std::numeric_limits<double>::epsilon());
  struct Candidate {
    SurfaceHit hit;
    bool ambiguous;
  };
  std::vector<Candidate> hits;
  for (SurfaceTriangle const* facet : nearby_triangles) {
    Point3 const& a = facet->geometry.vertices[0];
    Point3 const edge_a = Subtract(facet->geometry.vertices[1], a);
    Point3 const edge_b = Subtract(facet->geometry.vertices[2], a);
    Point3 const area_normal = Cross(edge_a, edge_b);
    double const normal_length = Length(area_normal);
    Point3 const determinant_vector = Cross(displacement, edge_b);
    double const determinant = Dot(edge_a, determinant_vector);
    if (std::abs(determinant) <=
        tolerances.grazing_fraction * normal_length * displacement_length) {
      continue;
    }
    double const inverse = 1.0 / determinant;
    Point3 const from_a = Subtract(origin, a);
    double const bary_a = Dot(from_a, determinant_vector) * inverse;
    Point3 const bary_vector = Cross(from_a, edge_a);
    double const bary_b = Dot(displacement, bary_vector) * inverse;
    double const fraction = Dot(edge_b, bary_vector) * inverse;
    if (fraction < -fraction_guard || fraction > 1.0 + fraction_guard ||
        bary_a < -fraction_guard || bary_b < -fraction_guard ||
        bary_a + bary_b > 1.0 + fraction_guard) {
      continue;
    }
    Point3 normal{};
    Point3 position{};
    for (int axis = 0; axis < 3; ++axis) {
      normal[axis] = area_normal[axis] / normal_length;
      position[axis] = origin[axis] + fraction * displacement[axis];
    }
    bool const ambiguous =
        fraction <= fraction_guard || fraction >= 1.0 - fraction_guard ||
        bary_a <= fraction_guard || bary_b <= fraction_guard ||
        bary_a + bary_b >= 1.0 - fraction_guard;
    hits.push_back({SurfaceHit{facet->id, fraction, position, normal,
                               Dot(displacement, normal) < 0.0},
                    ambiguous});
  }
  if (hits.empty()) {
    return std::nullopt;
  }
  std::sort(hits.begin(), hits.end(),
            [](Candidate const& a, Candidate const& b) {
              return a.hit.segment_fraction == b.hit.segment_fraction
                         ? a.hit.triangle_id < b.hit.triangle_id
                         : a.hit.segment_fraction < b.hit.segment_fraction;
            });
  if (hits.front().ambiguous) {
    throw std::invalid_argument(
        "Surface ray has an endpoint or edge hit on triangle " +
        std::to_string(hits.front().hit.triangle_id) + ".");
  }
  if (hits.size() > 1 &&
      hits[1].hit.segment_fraction - hits[0].hit.segment_fraction <=
          fraction_guard) {
    throw std::invalid_argument(
        "Surface ray has coincident hits on triangles " +
        std::to_string(hits[0].hit.triangle_id) + " and " +
        std::to_string(hits[1].hit.triangle_id) + ".");
  }
  return hits.front().hit;
}

} // namespace lbm3d::preprocess
