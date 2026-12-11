#include "FirstHitSupport.H"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace lbm3d::preprocess {
namespace {

struct Halfspace {
  Point3 normal;
  double offset;
};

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

std::vector<Halfspace> FacesAsHalfspaces(ConvexPolyhedron const& polyhedron) {
  std::vector<Halfspace> planes;
  planes.reserve(polyhedron.size());
  for (auto const& face : polyhedron) {
    Point3 outward{};
    double length = 0.0;
    for (std::size_t first = 1; first < face.size() && length == 0.0; ++first) {
      for (std::size_t second = first + 1; second < face.size(); ++second) {
        outward = Cross(Subtract(face[first], face[0]),
                        Subtract(face[second], face[0]));
        length = Length(outward);
        if (length > 0.0) {
          break;
        }
      }
    }
    if (length == 0.0) {
      throw std::runtime_error("First-hit support has a degenerate face.");
    }
    Point3 inward{};
    for (int axis = 0; axis < 3; ++axis) {
      inward[axis] = -outward[axis] / length;
    }
    planes.push_back({inward, Dot(inward, face[0])});
  }
  return planes;
}

ConvexPolyhedron Intersect(ConvexPolyhedron piece,
                           std::vector<Halfspace> const& planes,
                           double tolerance) {
  for (Halfspace const& plane : planes) {
    piece = ClipConvexPolyhedron(piece, plane.normal, plane.offset, tolerance);
    if (piece.empty()) {
      break;
    }
  }
  return piece;
}

std::vector<ConvexPolyhedron>
SubtractConvex(ConvexPolyhedron piece, std::vector<Halfspace> const& occluder,
               double tolerance, double volume_guard) {
  std::vector<ConvexPolyhedron> outside;
  for (Halfspace const& plane : occluder) {
    Point3 opposite{-plane.normal[0], -plane.normal[1], -plane.normal[2]};
    auto rejected =
        ClipConvexPolyhedron(piece, opposite, -plane.offset, tolerance);
    if (ConvexPolyhedronMoment(rejected).volume > volume_guard) {
      outside.push_back(std::move(rejected));
    }
    piece = ClipConvexPolyhedron(piece, plane.normal, plane.offset, tolerance);
    if (piece.empty()) {
      break;
    }
  }
  return outside;
}

Halfspace EarlierHit(SurfelRecord const& candidate,
                     SurfelRecord const& competitor,
                     Point3 const& displacement) {
  auto const arrival = [&](SurfelRecord const& surfel) {
    double const normal_speed = Dot(surfel.geometry.normal, displacement);
    double const offset =
        Dot(surfel.geometry.normal, surfel.geometry.vertices.front());
    std::array<double, 4> coefficients{};
    coefficients[0] = offset / normal_speed;
    for (int axis = 0; axis < 3; ++axis) {
      coefficients[axis + 1] = -surfel.geometry.normal[axis] / normal_speed;
    }
    return coefficients;
  };
  auto const candidate_time = arrival(candidate);
  auto const competitor_time = arrival(competitor);
  Halfspace earlier{};
  earlier.offset = competitor_time[0] - candidate_time[0];
  for (int axis = 0; axis < 3; ++axis) {
    earlier.normal[axis] = candidate_time[axis + 1] - competitor_time[axis + 1];
  }
  return earlier;
}

} // namespace

VolumeMoment
FirstHitSupportMoment(SurfelRecord const& candidate,
                      std::vector<SurfelRecord const*> const& nearby_surfels,
                      Point3 const& displacement, VoxelBox const& source_voxel,
                      std::vector<ConvexPolyhedron> const& fluid_regions,
                      SurfelTolerances const& tolerances) {
  Point3 const sweep{-displacement[0], -displacement[1], -displacement[2]};
  auto const support = SweptSurfelSourcePolyhedron(candidate.geometry, sweep,
                                                   source_voxel, tolerances);
  if (support.empty() || fluid_regions.empty()) {
    return {};
  }
  double const cell_volume = (source_voxel.upper[0] - source_voxel.lower[0]) *
                             (source_voxel.upper[1] - source_voxel.lower[1]) *
                             (source_voxel.upper[2] - source_voxel.lower[2]);
  double const volume_guard =
      geometric_zero_epsilon_squared * std::numeric_limits<double>::epsilon() *
      std::numeric_limits<double>::epsilon() * cell_volume;
  double const width =
      std::max({source_voxel.upper[0] - source_voxel.lower[0],
                source_voxel.upper[1] - source_voxel.lower[1],
                source_voxel.upper[2] - source_voxel.lower[2]});
  double const tolerance = tolerances.clipping_fraction * width;
  auto const support_planes = FacesAsHalfspaces(support);
  std::vector<ConvexPolyhedron> remaining;
  for (auto const& fluid : fluid_regions) {
    auto piece = Intersect(fluid, support_planes, tolerance);
    if (ConvexPolyhedronMoment(piece).volume > volume_guard) {
      remaining.push_back(std::move(piece));
    }
  }
  if (remaining.empty()) {
    return {};
  }
  auto ordered_surfels = nearby_surfels;
  std::sort(ordered_surfels.begin(), ordered_surfels.end(),
            [](SurfelRecord const* a, SurfelRecord const* b) {
              return std::tie(a->triangle_id, a->cell) <
                     std::tie(b->triangle_id, b->cell);
            });
  double const fraction_guard = std::max(
      tolerances.clipping_fraction,
      reflection_plane_guard_ulps * std::numeric_limits<double>::epsilon());
  for (SurfelRecord const* competitor : ordered_surfels) {
    if (competitor == &candidate ||
        Dot(competitor->geometry.normal, displacement) >=
            -tolerances.grazing_fraction * Length(displacement)) {
      continue;
    }
    auto const competing_support = SweptSurfelSourcePolyhedron(
        competitor->geometry, sweep, source_voxel, tolerances);
    if (competing_support.empty()) {
      continue;
    }
    auto occluder = FacesAsHalfspaces(competing_support);
    Halfspace const earlier = EarlierHit(candidate, *competitor, displacement);
    if (Length(earlier.normal) * width <= fraction_guard) {
      if (earlier.offset >= -fraction_guard) {
        continue;
      }
    } else {
      occluder.push_back(earlier);
    }
    std::vector<ConvexPolyhedron> next;
    for (auto& piece : remaining) {
      auto outside =
          SubtractConvex(std::move(piece), occluder, tolerance, volume_guard);
      next.insert(next.end(), std::make_move_iterator(outside.begin()),
                  std::make_move_iterator(outside.end()));
    }
    remaining = std::move(next);
    if (remaining.empty()) {
      break;
    }
  }
  long double volume = 0.0L;
  std::array<long double, 3> first{};
  for (auto const& piece : remaining) {
    VolumeMoment const moment = ConvexPolyhedronMoment(piece);
    volume += moment.volume;
    for (int axis = 0; axis < 3; ++axis) {
      first[axis] += moment.volume * moment.centroid[axis];
    }
  }
  VolumeMoment result;
  result.volume = static_cast<double>(volume);
  if (volume > 0.0L) {
    for (int axis = 0; axis < 3; ++axis) {
      result.centroid[axis] = static_cast<double>(first[axis] / volume);
    }
  }
  return result;
}

} // namespace lbm3d::preprocess
