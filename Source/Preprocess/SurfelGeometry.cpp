#include "SurfelGeometry.H"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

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

Point3 Add(Point3 const& a, Point3 const& b) {
  return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

double Length(Point3 const& a) {
  return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}

void AppendDistinct(std::vector<Point3>& polygon, Point3 const& point) {
  if (polygon.empty() || polygon.back() != point) {
    polygon.push_back(point);
  }
}

std::vector<Point3> ClipPlane(std::vector<Point3> const& polygon, int axis,
                              double position, double sign) {
  std::vector<Point3> clipped;
  if (polygon.empty()) {
    return clipped;
  }
  Point3 previous = polygon.back();
  double previous_distance = sign * (previous[axis] - position);
  for (Point3 const& current : polygon) {
    double const current_distance = sign * (current[axis] - position);
    if ((previous_distance < 0.0) != (current_distance < 0.0)) {
      double const fraction =
          previous_distance / (previous_distance - current_distance);
      Point3 intersection;
      for (int d = 0; d < 3; ++d) {
        intersection[d] = previous[d] + fraction * (current[d] - previous[d]);
      }
      AppendDistinct(clipped, intersection);
    }
    if (current_distance >= 0.0) {
      AppendDistinct(clipped, current);
    }
    previous = current;
    previous_distance = current_distance;
  }
  if (clipped.size() > 1 && clipped.front() == clipped.back()) {
    clipped.pop_back();
  }
  return clipped;
}

using Polyhedron = std::vector<std::vector<Point3>>;

void AddUnique(std::vector<Point3>& points, Point3 const& candidate,
               double tolerance_squared) {
  for (Point3 const& point : points) {
    Point3 const delta = Subtract(point, candidate);
    if (Dot(delta, delta) <= tolerance_squared) {
      return;
    }
  }
  points.push_back(candidate);
}

Polyhedron ClipVolumePlane(Polyhedron const& faces, Point3 const& inward_normal,
                           double offset, double tolerance) {
  Polyhedron clipped_faces;
  std::vector<Point3> cap_points;
  bool has_inside = false;
  bool has_outside = false;
  for (auto const& face : faces) {
    std::vector<Point3> clipped;
    Point3 previous = face.back();
    double previous_distance = Dot(inward_normal, previous) - offset;
    for (Point3 const& current : face) {
      double const current_distance = Dot(inward_normal, current) - offset;
      has_inside = has_inside || current_distance > 0.0;
      has_outside = has_outside || current_distance < 0.0;
      if ((previous_distance < 0.0) != (current_distance < 0.0)) {
        double const fraction =
            previous_distance / (previous_distance - current_distance);
        Point3 intersection;
        for (int d = 0; d < 3; ++d) {
          intersection[d] = previous[d] + fraction * (current[d] - previous[d]);
        }
        AppendDistinct(clipped, intersection);
        AddUnique(cap_points, intersection, tolerance * tolerance);
      }
      if (current_distance >= 0.0) {
        AppendDistinct(clipped, current);
        if (current_distance == 0.0) {
          AddUnique(cap_points, current, tolerance * tolerance);
        }
      }
      previous = current;
      previous_distance = current_distance;
    }
    if (clipped.size() > 1 && clipped.front() == clipped.back()) {
      clipped.pop_back();
    }
    if (clipped.size() >= 3) {
      clipped_faces.push_back(std::move(clipped));
    }
  }
  if (!has_inside) {
    return {};
  }
  if (has_outside && cap_points.size() >= 3) {
    Point3 center{};
    for (Point3 const& point : cap_points) {
      center = Add(center, point);
    }
    for (double& component : center) {
      component /= static_cast<double>(cap_points.size());
    }
    Point3 normal{-inward_normal[0], -inward_normal[1], -inward_normal[2]};
    Point3 basis_u{};
    basis_u[std::abs(normal[0]) < std::abs(normal[1]) ? 0 : 1] = 1.0;
    basis_u = Cross(normal, basis_u);
    Point3 const basis_v = Cross(normal, basis_u);
    std::sort(cap_points.begin(), cap_points.end(),
              [&](Point3 const& a, Point3 const& b) {
                Point3 const ra = Subtract(a, center);
                Point3 const rb = Subtract(b, center);
                return std::atan2(Dot(ra, basis_v), Dot(ra, basis_u)) <
                       std::atan2(Dot(rb, basis_v), Dot(rb, basis_u));
              });
    clipped_faces.push_back(std::move(cap_points));
  }
  return clipped_faces;
}

Point3 PolyhedronInteriorOrigin(Polyhedron const& faces) {
  Point3 const anchor = faces.front().front();
  Point3 mean_offset{};
  std::size_t vertex_count = 0;
  for (auto const& face : faces) {
    for (Point3 const& vertex : face) {
      mean_offset = Add(mean_offset, Subtract(vertex, anchor));
      ++vertex_count;
    }
  }
  for (double& component : mean_offset) {
    component /= static_cast<double>(vertex_count);
  }
  return Add(anchor, mean_offset);
}

VolumeMoment PolyhedronMeasure(Polyhedron const& faces) {
  if (faces.empty()) {
    return {};
  }
  Point3 const origin = PolyhedronInteriorOrigin(faces);
  double signed_volume = 0.0;
  Point3 first_moment{};
  for (auto const& face : faces) {
    for (std::size_t p = 1; p + 1 < face.size(); ++p) {
      Point3 const a = Subtract(face[0], origin);
      Point3 const b = Subtract(face[p], origin);
      Point3 const c = Subtract(face[p + 1], origin);
      double const tetra_volume = Dot(a, Cross(b, c)) / 6.0;
      signed_volume += tetra_volume;
      for (int d = 0; d < 3; ++d) {
        first_moment[d] += tetra_volume * (a[d] + b[d] + c[d]) / 4.0;
      }
    }
  }
  if (signed_volume == 0.0) {
    return {};
  }
  VolumeMoment result;
  result.volume = std::abs(signed_volume);
  for (int d = 0; d < 3; ++d) {
    result.centroid[d] = origin[d] + first_moment[d] / signed_volume;
  }
  return result;
}

SweptVolumeMoments PolyhedronMoments(Polyhedron const& faces,
                                     Point3 const& reference) {
  if (faces.empty()) {
    return {};
  }
  Point3 const origin = PolyhedronInteriorOrigin(faces);
  Point3 const shift = Subtract(origin, reference);
  double signed_volume = 0.0;
  Point3 first_local{};
  SymmetricSecondMoment second_local;
  for (auto const& face : faces) {
    for (std::size_t p = 1; p + 1 < face.size(); ++p) {
      Point3 const a = Subtract(face[0], origin);
      Point3 const b = Subtract(face[p], origin);
      Point3 const c = Subtract(face[p + 1], origin);
      double const tetra_volume = Dot(a, Cross(b, c)) / 6.0;
      signed_volume += tetra_volume;
      Point3 const sum{a[0] + b[0] + c[0], a[1] + b[1] + c[1],
                       a[2] + b[2] + c[2]};
      for (int d = 0; d < 3; ++d) {
        first_local[d] += tetra_volume * sum[d] / 4.0;
      }
      auto const second = [&](int i, int j) {
        return tetra_volume *
               (sum[i] * sum[j] + a[i] * a[j] + b[i] * b[j] + c[i] * c[j]) /
               20.0;
      };
      second_local.xx += second(0, 0);
      second_local.xy += second(0, 1);
      second_local.xz += second(0, 2);
      second_local.yy += second(1, 1);
      second_local.yz += second(1, 2);
      second_local.zz += second(2, 2);
    }
  }
  if (signed_volume == 0.0) {
    return {};
  }
  double const orientation = signed_volume > 0.0 ? 1.0 : -1.0;
  SweptVolumeMoments result;
  result.volume = orientation * signed_volume;
  for (int d = 0; d < 3; ++d) {
    result.first_moment[d] =
        orientation * (first_local[d] + signed_volume * shift[d]);
  }
  auto const center_second = [&](double local, int i, int j) {
    return orientation *
           (local - first_local[i] * first_local[j] / signed_volume);
  };
  result.central_second_moment.xx = center_second(second_local.xx, 0, 0);
  result.central_second_moment.xy = center_second(second_local.xy, 0, 1);
  result.central_second_moment.xz = center_second(second_local.xz, 0, 2);
  result.central_second_moment.yy = center_second(second_local.yy, 1, 1);
  result.central_second_moment.yz = center_second(second_local.yz, 1, 2);
  result.central_second_moment.zz = center_second(second_local.zz, 2, 2);
  return result;
}

Polyhedron VoxelFaces(VoxelBox const& box) {
  auto const& lo = box.lower;
  auto const& hi = box.upper;
  Point3 const p000{lo[0], lo[1], lo[2]};
  Point3 const p001{lo[0], lo[1], hi[2]};
  Point3 const p010{lo[0], hi[1], lo[2]};
  Point3 const p011{lo[0], hi[1], hi[2]};
  Point3 const p100{hi[0], lo[1], lo[2]};
  Point3 const p101{hi[0], lo[1], hi[2]};
  Point3 const p110{hi[0], hi[1], lo[2]};
  Point3 const p111{hi[0], hi[1], hi[2]};
  return {{p000, p001, p011, p010}, {p100, p110, p111, p101},
          {p000, p100, p101, p001}, {p010, p011, p111, p110},
          {p000, p010, p110, p100}, {p001, p101, p111, p011}};
}

} // namespace

ClippedSurfel ClipTriangleToVoxel(Triangle const& triangle,
                                  VoxelBox const& voxel,
                                  SurfelTolerances const& tolerances) {
  std::vector<Point3> polygon(triangle.vertices.begin(),
                              triangle.vertices.end());
  for (int d = 0; d < 3; ++d) {
    polygon = ClipPlane(polygon, d, voxel.lower[d], 1.0);
    polygon = ClipPlane(polygon, d, voxel.upper[d], -1.0);
  }

  ClippedSurfel surfel;
  if (polygon.size() < 3) {
    return surfel;
  }
  // A facet lying exactly on a grid face belongs to the voxel on that
  // face's upper side. This prevents duplicate records in neighboring boxes.
  for (int d = 0; d < 3; ++d) {
    bool on_upper_face = true;
    for (Point3 const& vertex : polygon) {
      on_upper_face = on_upper_face && vertex[d] == voxel.upper[d];
    }
    if (on_upper_face) {
      return surfel;
    }
  }
  Point3 const orientation =
      Cross(Subtract(triangle.vertices[1], triangle.vertices[0]),
            Subtract(triangle.vertices[2], triangle.vertices[0]));
  double const orientation_length = Length(orientation);
  if (orientation_length == 0.0) {
    return surfel;
  }
  for (int d = 0; d < 3; ++d) {
    surfel.normal[d] = orientation[d] / orientation_length;
  }

  Point3 const origin = polygon[0];
  for (std::size_t p = 1; p + 1 < polygon.size(); ++p) {
    Point3 const cross =
        Cross(Subtract(polygon[p], origin), Subtract(polygon[p + 1], origin));
    double const area = 0.5 * Length(cross);
    surfel.area += area;
    for (int d = 0; d < 3; ++d) {
      surfel.centroid[d] +=
          area * (origin[d] + polygon[p][d] + polygon[p + 1][d]) / 3.0;
    }
  }
  double const max_face_area = std::max(
      {(voxel.upper[0] - voxel.lower[0]) * (voxel.upper[1] - voxel.lower[1]),
       (voxel.upper[0] - voxel.lower[0]) * (voxel.upper[2] - voxel.lower[2]),
       (voxel.upper[1] - voxel.lower[1]) * (voxel.upper[2] - voxel.lower[2])});
  // A line contact can leave a roundoff-sized polygon after voxel clipping.
  if (surfel.area <= tolerances.area_fraction * max_face_area) {
    return {};
  }
  for (int d = 0; d < 3; ++d) {
    surfel.centroid[d] /= surfel.area;
  }
  surfel.vertices = std::move(polygon);
  return surfel;
}

namespace {

Polyhedron SweptSurfelVoxelPolyhedron(ClippedSurfel const& surfel,
                                      Point3 const& sweep,
                                      VoxelBox const& voxel,
                                      SurfelTolerances const& tolerances) {
  if (surfel.area == 0.0 || Dot(sweep, surfel.normal) <=
                                tolerances.grazing_fraction * Length(sweep)) {
    return {};
  }
  std::size_t const count = surfel.vertices.size();
  Polyhedron faces;
  faces.reserve(count + 2);
  faces.push_back(surfel.vertices);
  std::vector<Point3> far_face;
  far_face.reserve(count);
  for (Point3 const& point : surfel.vertices) {
    far_face.push_back(Add(point, sweep));
  }
  faces.push_back(far_face);
  for (std::size_t p = 0; p < count; ++p) {
    std::size_t const next = (p + 1) % count;
    faces.push_back({surfel.vertices[p], surfel.vertices[next], far_face[next],
                     far_face[p]});
  }

  faces.erase(std::remove_if(faces.begin(), faces.end(),
                             [](auto const& face) {
                               Point3 const normal =
                                   Cross(Subtract(face[1], face[0]),
                                         Subtract(face[2], face[0]));
                               return Length(normal) == 0.0;
                             }),
              faces.end());

  Point3 prism_center = surfel.centroid;
  for (int d = 0; d < 3; ++d) {
    prism_center[d] += 0.5 * sweep[d];
  }
  for (auto& face : faces) {
    Point3 const normal =
        Cross(Subtract(face[1], face[0]), Subtract(face[2], face[0]));
    Point3 center{};
    for (Point3 const& point : face) {
      center = Add(center, point);
    }
    for (double& component : center) {
      component /= static_cast<double>(face.size());
    }
    if (Dot(normal, Subtract(center, prism_center)) < 0.0) {
      std::reverse(face.begin(), face.end());
    }
  }

  double max_width = 0.0;
  for (int d = 0; d < 3; ++d) {
    max_width = std::max(max_width, voxel.upper[d] - voxel.lower[d]);
  }
  double const tolerance = max_width * tolerances.clipping_fraction;
  for (int d = 0; d < 3; ++d) {
    Point3 inward_normal{};
    inward_normal[d] = 1.0;
    faces = ClipVolumePlane(faces, inward_normal, voxel.lower[d], tolerance);
    inward_normal[d] = -1.0;
    faces = ClipVolumePlane(faces, inward_normal, -voxel.upper[d], tolerance);
    if (faces.empty()) {
      return {};
    }
  }
  return faces;
}

Polyhedron ClipVolumePlaneClassified(Polyhedron faces,
                                     Point3 const& inward_normal, double offset,
                                     double tolerance) {
  double minimum = std::numeric_limits<double>::infinity();
  double maximum = -std::numeric_limits<double>::infinity();
  for (auto const& face : faces) {
    for (Point3 const& vertex : face) {
      double const distance = Dot(inward_normal, vertex) - offset;
      minimum = std::min(minimum, distance);
      maximum = std::max(maximum, distance);
    }
  }
  double const plane_tolerance = tolerance * Length(inward_normal);
  if (maximum <= plane_tolerance) {
    return {};
  }
  if (minimum >= -plane_tolerance) {
    return faces;
  }
  return ClipVolumePlane(faces, inward_normal, offset, tolerance);
}

} // namespace

VolumeMoment SweptSurfelVoxelMoment(ClippedSurfel const& surfel,
                                    Point3 const& sweep, VoxelBox const& voxel,
                                    SurfelTolerances const& tolerances) {
  return PolyhedronMeasure(
      SweptSurfelVoxelPolyhedron(surfel, sweep, voxel, tolerances));
}

SweptVolumeMoments SweptSurfelVoxelMoments(ClippedSurfel const& surfel,
                                           Point3 const& sweep,
                                           VoxelBox const& source_voxel,
                                           SurfelTolerances const& tolerances) {
  return PolyhedronMoments(
      SweptSurfelVoxelPolyhedron(surfel, sweep, source_voxel, tolerances),
      source_voxel.lower);
}

VolumeMoment ReflectedSurfelVoxelMoment(ClippedSurfel const& surfel,
                                        Point3 const& sweep,
                                        VoxelBox const& source_voxel,
                                        VoxelBox const& target_voxel,
                                        SurfelTolerances const& tolerances) {
  Polyhedron faces =
      SweptSurfelVoxelPolyhedron(surfel, sweep, source_voxel, tolerances);
  if (faces.empty()) {
    return {};
  }

  // Work in source-voxel coordinates to keep target-plane distances accurate
  // even when the physical domain is far from the global origin.
  for (auto& face : faces) {
    for (Point3& vertex : face) {
      vertex = Subtract(vertex, source_voxel.lower);
    }
  }
  double const projected_sweep = Dot(surfel.normal, sweep);
  Point3 const wall_local = Subtract(surfel.vertices[0], source_voxel.lower);
  double const wall_projection = Dot(surfel.normal, wall_local);
  double max_width = 0.0;
  for (int d = 0; d < 3; ++d) {
    max_width =
        std::max(max_width, source_voxel.upper[d] - source_voxel.lower[d]);
    max_width =
        std::max(max_width, target_voxel.upper[d] - target_voxel.lower[d]);
  }
  double const tolerance = reflection_plane_guard_ulps *
                           std::numeric_limits<double>::epsilon() * max_width;
  for (int d = 0; d < 3; ++d) {
    Point3 row{};
    for (int component = 0; component < 3; ++component) {
      row[component] =
          (d == component ? 1.0 : 0.0) -
          2.0 * sweep[d] * surfel.normal[component] / projected_sweep;
    }
    double const reflected_offset =
        sweep[d] + 2.0 * sweep[d] * wall_projection / projected_sweep;
    faces = ClipVolumePlaneClassified(
        std::move(faces), row,
        target_voxel.lower[d] - source_voxel.lower[d] - reflected_offset,
        tolerance);
    if (faces.empty()) {
      return {};
    }
    Point3 const opposite_row{-row[0], -row[1], -row[2]};
    faces = ClipVolumePlaneClassified(
        std::move(faces), opposite_row,
        source_voxel.lower[d] - target_voxel.upper[d] + reflected_offset,
        tolerance);
    if (faces.empty()) {
      return {};
    }
  }
  VolumeMoment moment = PolyhedronMeasure(faces);
  if (moment.volume == 0.0) {
    return {};
  }
  moment.centroid = Add(moment.centroid, source_voxel.lower);
  return moment;
}

double SweptSurfelVoxelOverlap(ClippedSurfel const& surfel, Point3 const& sweep,
                               VoxelBox const& voxel,
                               SurfelTolerances const& tolerances) {
  return SweptSurfelVoxelMoment(surfel, sweep, voxel, tolerances).volume;
}

VolumeMoment ConvexSolidVoxelMoment(std::vector<Triangle> const& surface,
                                    VoxelBox const& voxel,
                                    SurfelTolerances const& tolerances) {
  if (surface.empty()) {
    return {};
  }
  Polyhedron faces = VoxelFaces(voxel);
  double max_width = 0.0;
  for (int d = 0; d < 3; ++d) {
    max_width = std::max(max_width, voxel.upper[d] - voxel.lower[d]);
  }
  double const tolerance = max_width * tolerances.clipping_fraction;
  for (Triangle const& triangle : surface) {
    Point3 const outward =
        Cross(Subtract(triangle.vertices[1], triangle.vertices[0]),
              Subtract(triangle.vertices[2], triangle.vertices[0]));
    Point3 const inward{-outward[0], -outward[1], -outward[2]};
    faces = ClipVolumePlane(faces, inward, Dot(inward, triangle.vertices[0]),
                            tolerance);
    if (faces.empty()) {
      return {};
    }
  }
  return PolyhedronMeasure(faces);
}

double ConvexSolidVoxelVolume(std::vector<Triangle> const& surface,
                              VoxelBox const& voxel,
                              SurfelTolerances const& tolerances) {
  return ConvexSolidVoxelMoment(surface, voxel, tolerances).volume;
}

namespace {

template <typename TriangleAt>
VolumeMoment ConvexFluidVoxelMomentFrom(std::size_t triangle_count,
                                        TriangleAt triangle_at,
                                        VoxelBox const& voxel) {
  Point3 widths{};
  double cell_volume = 1.0;
  for (int d = 0; d < 3; ++d) {
    widths[d] = voxel.upper[d] - voxel.lower[d];
    cell_volume *= widths[d];
  }
  if (triangle_count == 0) {
    return {cell_volume,
            {0.5 * (voxel.lower[0] + voxel.upper[0]),
             0.5 * (voxel.lower[1] + voxel.upper[1]),
             0.5 * (voxel.lower[2] + voxel.upper[2])}};
  }

  VoxelBox const local_voxel{{0.0, 0.0, 0.0}, widths};
  Polyhedron inside = VoxelFaces(local_voxel);
  // Count each fluid piece when it first lies outside a solid halfspace.
  double const tolerance = fluid_clip_guard_ulps *
                           std::numeric_limits<double>::epsilon() *
                           std::max({widths[0], widths[1], widths[2]});
  double fluid_volume = 0.0;
  Point3 fluid_first_moment{};
  auto collect = [&](Polyhedron const& faces) {
    VolumeMoment const part = PolyhedronMeasure(faces);
    fluid_volume += part.volume;
    for (int d = 0; d < 3; ++d) {
      fluid_first_moment[d] += part.volume * part.centroid[d];
    }
  };
  for (std::size_t index = 0; index < triangle_count; ++index) {
    Triangle const& triangle = triangle_at(index);
    Point3 const a = Subtract(triangle.vertices[0], voxel.lower);
    Point3 const b = Subtract(triangle.vertices[1], voxel.lower);
    Point3 const c = Subtract(triangle.vertices[2], voxel.lower);
    Point3 const outward = Cross(Subtract(b, a), Subtract(c, a));
    double const offset = Dot(outward, a);
    Point3 const farthest{outward[0] >= 0.0 ? widths[0] : 0.0,
                          outward[1] >= 0.0 ? widths[1] : 0.0,
                          outward[2] >= 0.0 ? widths[2] : 0.0};
    double const plane_tolerance = tolerance * Length(outward);
    if (Dot(outward, farthest) - offset < -plane_tolerance) {
      continue;
    }
    double minimum = std::numeric_limits<double>::infinity();
    double maximum = -std::numeric_limits<double>::infinity();
    for (auto const& face : inside) {
      for (Point3 const& point : face) {
        double const distance = Dot(outward, point) - offset;
        minimum = std::min(minimum, distance);
        maximum = std::max(maximum, distance);
      }
    }
    if (maximum <= plane_tolerance) {
      continue;
    }
    if (minimum >= -plane_tolerance) {
      collect(inside);
      break;
    }
    collect(ClipVolumePlane(inside, outward, offset, tolerance));
    Point3 const inward{-outward[0], -outward[1], -outward[2]};
    inside = ClipVolumePlane(inside, inward, -offset, tolerance);
    if (inside.empty()) {
      break;
    }
  }
  if (fluid_volume == 0.0) {
    return {};
  }
  VolumeMoment result;
  result.volume = fluid_volume;
  for (int d = 0; d < 3; ++d) {
    result.centroid[d] = voxel.lower[d] + fluid_first_moment[d] / fluid_volume;
  }
  return result;
}

} // namespace

VolumeMoment ConvexFluidVoxelMoment(std::vector<Triangle> const& surface,
                                    VoxelBox const& voxel) {
  return ConvexFluidVoxelMomentFrom(
      surface.size(),
      [&](std::size_t index) -> Triangle const& { return surface[index]; },
      voxel);
}

VolumeMoment ConvexFluidVoxelMoment(std::vector<SurfaceTriangle> const& surface,
                                    VoxelBox const& voxel) {
  return ConvexFluidVoxelMomentFrom(
      surface.size(),
      [&](std::size_t index) -> Triangle const& {
        return surface[index].geometry;
      },
      voxel);
}

VolumeMoment ClosedSolidVoxelMoment(std::vector<Triangle> const& surface,
                                    VoxelBox const& voxel, Point3 const& origin,
                                    SurfelTolerances const& tolerances) {
  double volume = 0.0;
  double absolute_volume = 0.0;
  Point3 first_moment{};
  for (Triangle const& face : surface) {
    Point3 const& a = face.vertices[0];
    Point3 const& b = face.vertices[1];
    Point3 const& c = face.vertices[2];
    double const signed_tetra = Dot(
        Subtract(a, origin), Cross(Subtract(b, origin), Subtract(c, origin)));
    if (signed_tetra == 0.0) {
      continue;
    }
    Point3 lower = origin;
    Point3 upper = origin;
    for (Point3 const& point : face.vertices) {
      for (int d = 0; d < 3; ++d) {
        lower[d] = std::min(lower[d], point[d]);
        upper[d] = std::max(upper[d], point[d]);
      }
    }
    bool disjoint = false;
    for (int d = 0; d < 3; ++d) {
      disjoint =
          disjoint || upper[d] <= voxel.lower[d] || lower[d] >= voxel.upper[d];
    }
    if (disjoint) {
      continue;
    }
    std::vector<Triangle> tetrahedron;
    tetrahedron.reserve(4);
    auto append_face = [&](Point3 const& p, Point3 const& q, Point3 const& r,
                           Point3 const& opposite) {
      Triangle triangle{{p, q, r}};
      if (Dot(Cross(Subtract(q, p), Subtract(r, p)), Subtract(opposite, p)) >
          0.0) {
        std::swap(triangle.vertices[1], triangle.vertices[2]);
      }
      tetrahedron.push_back(triangle);
    };
    append_face(a, b, c, origin);
    append_face(origin, a, b, c);
    append_face(origin, b, c, a);
    append_face(origin, c, a, b);
    VolumeMoment const overlap =
        ConvexSolidVoxelMoment(tetrahedron, voxel, tolerances);
    double const signed_overlap = std::copysign(overlap.volume, signed_tetra);
    volume += signed_overlap;
    absolute_volume += overlap.volume;
    for (int d = 0; d < 3; ++d) {
      first_moment[d] += signed_overlap * (overlap.centroid[d] - origin[d]);
    }
  }
  double const cell_volume = (voxel.upper[0] - voxel.lower[0]) *
                             (voxel.upper[1] - voxel.lower[1]) *
                             (voxel.upper[2] - voxel.lower[2]);
  double const tolerance = closed_volume_guard_ulps *
                           std::numeric_limits<double>::epsilon() *
                           std::max(cell_volume, absolute_volume);
  if (std::abs(volume) <= tolerance) {
    return {};
  }
  if (volume < -tolerance || volume > cell_volume + tolerance) {
    throw std::runtime_error("Closed surface has invalid voxel volume.");
  }
  VolumeMoment result;
  result.volume = volume;
  for (int d = 0; d < 3; ++d) {
    result.centroid[d] = origin[d] + first_moment[d] / volume;
  }
  return result;
}

} // namespace lbm3d::preprocess
