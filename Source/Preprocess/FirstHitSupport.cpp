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

std::vector<ConvexPolyhedron> BuildFirstHitSupportPieces(
    SurfelRecord const& candidate,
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
  return remaining;
}

namespace {

SweptVolumeMoments SumFullMoments(std::vector<ConvexPolyhedron> const& pieces,
                                  Point3 const& reference) {
  long double volume = 0.0L;
  std::array<long double, 3> first{};
  std::vector<SweptVolumeMoments> individual;
  individual.reserve(pieces.size());
  for (auto const& piece : pieces) {
    SweptVolumeMoments const moment = ConvexPolyhedronMoments(piece, reference);
    individual.push_back(moment);
    volume += moment.volume;
    for (int axis = 0; axis < 3; ++axis) {
      first[axis] += moment.first_moment[axis];
    }
  }
  SweptVolumeMoments result;
  result.volume = static_cast<double>(volume);
  if (volume > 0.0L) {
    for (int axis = 0; axis < 3; ++axis) {
      result.first_moment[axis] = static_cast<double>(first[axis]);
    }
    for (SweptVolumeMoments const& moment : individual) {
      if (moment.volume == 0.0) {
        continue;
      }
      std::array<long double, 3> delta{};
      for (int axis = 0; axis < 3; ++axis) {
        delta[axis] =
            moment.first_moment[axis] / moment.volume - first[axis] / volume;
      }
      auto& second = result.central_second_moment;
      auto const& piece_second = moment.central_second_moment;
      second.xx += piece_second.xx + moment.volume * delta[0] * delta[0];
      second.xy += piece_second.xy + moment.volume * delta[0] * delta[1];
      second.xz += piece_second.xz + moment.volume * delta[0] * delta[2];
      second.yy += piece_second.yy + moment.volume * delta[1] * delta[1];
      second.yz += piece_second.yz + moment.volume * delta[1] * delta[2];
      second.zz += piece_second.zz + moment.volume * delta[2] * delta[2];
    }
  }
  return result;
}

VolumeMoment AsVolumeMoment(SweptVolumeMoments const& moments,
                            Point3 const& reference) {
  VolumeMoment result;
  result.volume = moments.volume;
  if (moments.volume > 0.0) {
    for (int axis = 0; axis < 3; ++axis) {
      result.centroid[axis] =
          reference[axis] + moments.first_moment[axis] / moments.volume;
    }
  }
  return result;
}

} // namespace

VolumeMoment
FirstHitSupportMoment(SurfelRecord const& candidate,
                      std::vector<SurfelRecord const*> const& nearby_surfels,
                      Point3 const& displacement, VoxelBox const& source_voxel,
                      std::vector<ConvexPolyhedron> const& fluid_regions,
                      SurfelTolerances const& tolerances) {
  return AsVolumeMoment(
      FirstHitSupportMoments(
          BuildFirstHitSupportPieces(candidate, nearby_surfels, displacement,
                                     source_voxel, fluid_regions, tolerances),
          source_voxel),
      source_voxel.lower);
}

SweptVolumeMoments
FirstHitSupportMoments(std::vector<ConvexPolyhedron> const& source_pieces,
                       VoxelBox const& source_voxel) {
  return SumFullMoments(source_pieces, source_voxel.lower);
}

SweptVolumeMoments FirstHitReflectedTargetMoments(
    std::vector<ConvexPolyhedron> const& source_pieces,
    SurfelRecord const& candidate, Point3 const& displacement,
    VoxelBox const& source_voxel, VoxelBox const& target_voxel,
    SurfelTolerances const& tolerances) {
  if (source_pieces.empty()) {
    return {};
  }
  Point3 const sweep{-displacement[0], -displacement[1], -displacement[2]};
  Point3 const& normal = candidate.geometry.normal;
  double const projected_sweep = Dot(normal, sweep);
  Point3 const wall_local =
      Subtract(candidate.geometry.vertices.front(), source_voxel.lower);
  double const wall_projection = Dot(normal, wall_local);
  double width = 0.0;
  for (int axis = 0; axis < 3; ++axis) {
    width =
        std::max(width, source_voxel.upper[axis] - source_voxel.lower[axis]);
    width =
        std::max(width, target_voxel.upper[axis] - target_voxel.lower[axis]);
  }
  double const tolerance = reflection_plane_guard_ulps *
                           std::numeric_limits<double>::epsilon() * width;
  std::vector<ConvexPolyhedron> target_pieces;
  for (auto const& source_piece : source_pieces) {
    ConvexPolyhedron piece = source_piece;
    for (auto& face : piece) {
      for (Point3& vertex : face) {
        vertex = Subtract(vertex, source_voxel.lower);
      }
    }
    for (int axis = 0; axis < 3 && !piece.empty(); ++axis) {
      Point3 row{};
      for (int component = 0; component < 3; ++component) {
        row[component] =
            (axis == component ? 1.0 : 0.0) -
            2.0 * sweep[axis] * normal[component] / projected_sweep;
      }
      double const offset =
          sweep[axis] + 2.0 * sweep[axis] * wall_projection / projected_sweep;
      piece = ClipConvexPolyhedron(piece, row,
                                   target_voxel.lower[axis] -
                                       source_voxel.lower[axis] - offset,
                                   tolerance);
      Point3 opposite{-row[0], -row[1], -row[2]};
      piece = ClipConvexPolyhedron(piece, opposite,
                                   source_voxel.lower[axis] -
                                       target_voxel.upper[axis] + offset,
                                   tolerance);
    }
    if (!piece.empty()) {
      target_pieces.push_back(std::move(piece));
    }
  }
  return SumFullMoments(target_pieces, {});
}

VolumeMoment FirstHitReflectedTargetMoment(
    std::vector<ConvexPolyhedron> const& source_pieces,
    SurfelRecord const& candidate, Point3 const& displacement,
    VoxelBox const& source_voxel, VoxelBox const& target_voxel,
    SurfelTolerances const& tolerances) {
  return AsVolumeMoment(
      FirstHitReflectedTargetMoments(source_pieces, candidate, displacement,
                                     source_voxel, target_voxel, tolerances),
      source_voxel.lower);
}

std::vector<FirstHitTargetRoute> BuildFirstHitTargetRoutes(
    std::vector<ConvexPolyhedron> const& source_pieces,
    SurfelRecord const& candidate, std::array<int, 3> const& source_cell,
    std::array<int, 3> const& direction, Point3 const& domain_lower,
    Point3 const& cell_size, SurfelTolerances const& tolerances) {
  VoxelBox source_voxel;
  Point3 displacement{};
  for (int axis = 0; axis < 3; ++axis) {
    source_voxel.lower[axis] =
        domain_lower[axis] + source_cell[axis] * cell_size[axis];
    source_voxel.upper[axis] = source_voxel.lower[axis] + cell_size[axis];
    displacement[axis] = direction[axis] * cell_size[axis];
  }
  double const cell_volume = cell_size[0] * cell_size[1] * cell_size[2];
  double const volume_guard =
      geometric_zero_epsilon_squared * std::numeric_limits<double>::epsilon() *
      std::numeric_limits<double>::epsilon() * cell_volume;
  std::vector<FirstHitTargetRoute> routes;
  for (int dz = direction[2] == 0 ? 0 : -1; dz <= (direction[2] == 0 ? 0 : 1);
       ++dz) {
    for (int dy = direction[1] == 0 ? 0 : -1; dy <= (direction[1] == 0 ? 0 : 1);
         ++dy) {
      for (int dx = direction[0] == 0 ? 0 : -1;
           dx <= (direction[0] == 0 ? 0 : 1); ++dx) {
        std::array<int, 3> const target_cell{
            source_cell[0] + dx, source_cell[1] + dy, source_cell[2] + dz};
        VoxelBox target_voxel;
        for (int axis = 0; axis < 3; ++axis) {
          target_voxel.lower[axis] =
              domain_lower[axis] + target_cell[axis] * cell_size[axis];
          target_voxel.upper[axis] = target_voxel.lower[axis] + cell_size[axis];
        }
        SweptVolumeMoments const moments = FirstHitReflectedTargetMoments(
            source_pieces, candidate, displacement, source_voxel, target_voxel,
            tolerances);
        if (moments.volume > volume_guard) {
          routes.push_back({target_cell, moments});
        }
      }
    }
  }
  return routes;
}

} // namespace lbm3d::preprocess
