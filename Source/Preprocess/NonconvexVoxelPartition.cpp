#include "NonconvexVoxelPartition.H"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace lbm3d::preprocess {
namespace {

constexpr double arrangement_plane_roundoff_ulps = 128.0;
constexpr double arrangement_volume_roundoff_ulps = 4096.0;

using Face = std::vector<Point3>;
using Polyhedron = std::vector<Face>;

struct Plane {
  Point3 normal;
  double offset;
};

struct Cell {
  Polyhedron faces;
  std::vector<char> sides;
  VolumeMoment moment;
};

Point3 Subtract(Point3 const& a, Point3 const& b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

Point3 Add(Point3 const& a, Point3 const& b) {
  return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

Point3 Cross(Point3 const& a, Point3 const& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}

double Dot(Point3 const& a, Point3 const& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

double Length(Point3 const& a) { return std::sqrt(Dot(a, a)); }

double Distance(Plane const& plane, Point3 const& point) {
  return Dot(plane.normal, point) - plane.offset;
}

Polyhedron CubeFaces(Point3 const& widths) {
  Point3 const p000{0.0, 0.0, 0.0};
  Point3 const p001{0.0, 0.0, widths[2]};
  Point3 const p010{0.0, widths[1], 0.0};
  Point3 const p011{0.0, widths[1], widths[2]};
  Point3 const p100{widths[0], 0.0, 0.0};
  Point3 const p101{widths[0], 0.0, widths[2]};
  Point3 const p110{widths[0], widths[1], 0.0};
  Point3 const p111{widths[0], widths[1], widths[2]};
  return {{p000, p001, p011, p010}, {p100, p110, p111, p101},
          {p000, p100, p101, p001}, {p010, p011, p111, p110},
          {p000, p010, p110, p100}, {p001, p101, p111, p011}};
}

Point3 InteriorPoint(Polyhedron const& faces) {
  Point3 mean{};
  std::size_t count = 0;
  for (Face const& face : faces) {
    for (Point3 const& point : face) {
      mean = Add(mean, point);
      ++count;
    }
  }
  for (double& coordinate : mean) {
    coordinate /= static_cast<double>(count);
  }
  return mean;
}

double PolygonArea(Face const& face) {
  Point3 const& origin = face[0];
  double area = 0.0;
  for (std::size_t index = 1; index + 1 < face.size(); ++index) {
    area += Length(Cross(Subtract(face[index], origin),
                         Subtract(face[index + 1], origin))) /
            2.0;
  }
  return area;
}

VolumeMoment PolyhedronMoment(Polyhedron const& faces) {
  Point3 const origin = InteriorPoint(faces);
  long double volume = 0.0L;
  std::array<long double, 3> first{};
  for (Face const& face : faces) {
    for (std::size_t index = 1; index + 1 < face.size(); ++index) {
      Point3 const a = Subtract(face[0], origin);
      Point3 const b = Subtract(face[index], origin);
      Point3 const c = Subtract(face[index + 1], origin);
      long double const tetra =
          static_cast<long double>(Dot(a, Cross(b, c))) / 6.0L;
      volume += tetra;
      for (int axis = 0; axis < 3; ++axis) {
        first[axis] += tetra * (a[axis] + b[axis] + c[axis]) / 4.0L;
      }
    }
  }
  if (volume <= 0.0L) {
    throw std::runtime_error(
        "Nonconvex voxel arrangement contains a nonpositive subcell.");
  }
  VolumeMoment result;
  result.volume = static_cast<double>(volume);
  for (int axis = 0; axis < 3; ++axis) {
    result.centroid[axis] =
        origin[axis] + static_cast<double>(first[axis] / volume);
  }
  return result;
}

void AppendDistinct(Face& face, Point3 const& point) {
  if (face.empty() || face.back() != point) {
    face.push_back(point);
  }
}

void AppendCapPoint(Face& points, Point3 const& candidate,
                    double roundoff_squared) {
  for (Point3 const& point : points) {
    Point3 const delta = Subtract(candidate, point);
    if (Dot(delta, delta) <= roundoff_squared) {
      return;
    }
  }
  points.push_back(candidate);
}

Polyhedron Clip(Polyhedron const& faces, Plane const& plane, bool positive,
                double roundoff, double area_guard) {
  Polyhedron clipped_faces;
  Face cap_points;
  for (Face const& face : faces) {
    Face clipped;
    Point3 previous = face.back();
    double previous_distance = Distance(plane, previous);
    for (Point3 const& current : face) {
      double const current_distance = Distance(plane, current);
      bool const previous_inside =
          positive ? previous_distance >= 0.0 : previous_distance <= 0.0;
      bool const current_inside =
          positive ? current_distance >= 0.0 : current_distance <= 0.0;
      if (previous_inside != current_inside) {
        double const fraction =
            previous_distance / (previous_distance - current_distance);
        Point3 intersection{};
        for (int axis = 0; axis < 3; ++axis) {
          intersection[axis] =
              previous[axis] + fraction * (current[axis] - previous[axis]);
        }
        AppendDistinct(clipped, intersection);
        AppendCapPoint(cap_points, intersection, roundoff * roundoff);
      }
      if (current_inside) {
        AppendDistinct(clipped, current);
        if (std::abs(current_distance) <= roundoff) {
          AppendCapPoint(cap_points, current, roundoff * roundoff);
        }
      }
      previous = current;
      previous_distance = current_distance;
    }
    if (clipped.size() > 1 && clipped.front() == clipped.back()) {
      clipped.pop_back();
    }
    if (clipped.size() >= 3 && PolygonArea(clipped) > area_guard) {
      clipped_faces.push_back(std::move(clipped));
    }
  }
  if (cap_points.size() >= 3) {
    Point3 center{};
    for (Point3 const& point : cap_points) {
      center = Add(center, point);
    }
    for (double& coordinate : center) {
      coordinate /= static_cast<double>(cap_points.size());
    }
    Point3 const outward =
        positive ? Point3{-plane.normal[0], -plane.normal[1], -plane.normal[2]}
                 : plane.normal;
    Point3 reference{};
    int axis = 0;
    for (int next = 1; next < 3; ++next) {
      if (std::abs(outward[next]) < std::abs(outward[axis])) {
        axis = next;
      }
    }
    reference[axis] = 1.0;
    Point3 basis_u = Cross(outward, reference);
    double const basis_length = Length(basis_u);
    for (double& coordinate : basis_u) {
      coordinate /= basis_length;
    }
    Point3 const basis_v = Cross(outward, basis_u);
    std::sort(cap_points.begin(), cap_points.end(),
              [&](Point3 const& a, Point3 const& b) {
                Point3 const ra = Subtract(a, center);
                Point3 const rb = Subtract(b, center);
                return std::atan2(Dot(ra, basis_v), Dot(ra, basis_u)) <
                       std::atan2(Dot(rb, basis_v), Dot(rb, basis_u));
              });
    if (PolygonArea(cap_points) > area_guard) {
      clipped_faces.push_back(std::move(cap_points));
    }
  }
  return clipped_faces;
}

Plane TrianglePlane(Triangle const& triangle, Point3 const& origin) {
  Point3 const a = Subtract(triangle.vertices[0], origin);
  Point3 const b = Subtract(triangle.vertices[1], origin);
  Point3 const c = Subtract(triangle.vertices[2], origin);
  Point3 normal = Cross(Subtract(b, a), Subtract(c, a));
  double const length = Length(normal);
  for (double& coordinate : normal) {
    coordinate /= length;
  }
  for (double const coordinate : normal) {
    if (coordinate != 0.0) {
      if (coordinate < 0.0) {
        for (double& value : normal) {
          value = -value;
        }
      }
      break;
    }
  }
  return {normal, Dot(normal, a)};
}

bool SamePlane(Plane const& a, Plane const& b, double offset_roundoff) {
  if (std::abs(a.offset - b.offset) > offset_roundoff) {
    return false;
  }
  for (int axis = 0; axis < 3; ++axis) {
    if (std::abs(a.normal[axis] - b.normal[axis]) >
        arrangement_plane_roundoff_ulps *
            std::numeric_limits<double>::epsilon()) {
      return false;
    }
  }
  return true;
}

double FaceAreaOnPlane(Polyhedron const& faces, Plane const& plane,
                       double roundoff) {
  double area = 0.0;
  for (Face const& face : faces) {
    bool on_plane = true;
    for (Point3 const& point : face) {
      on_plane = on_plane && std::abs(Distance(plane, point)) <= roundoff;
    }
    if (on_plane) {
      area += PolygonArea(face);
    }
  }
  return area;
}

std::size_t NeighborPlane(Cell const& a, Cell const& b) {
  std::size_t differing = a.sides.size();
  for (std::size_t plane = 0; plane < a.sides.size(); ++plane) {
    if (a.sides[plane] != b.sides[plane]) {
      if (differing != a.sides.size()) {
        return a.sides.size();
      }
      differing = plane;
    }
  }
  return differing;
}

} // namespace

struct NonconvexVoxelPartition::Data {
  VoxelBox voxel;
  std::vector<Plane> planes;
  std::vector<Cell> cells;
  double plane_roundoff = 0.0;
  double area_guard = 0.0;
};

NonconvexVoxelPartition::NonconvexVoxelPartition(
    std::vector<Triangle> const& local_triangles, VoxelBox const& voxel,
    SurfelTolerances const& tolerances) {
  auto data = std::make_unique<Data>();
  data->voxel = voxel;
  Point3 widths{};
  for (int axis = 0; axis < 3; ++axis) {
    widths[axis] = voxel.upper[axis] - voxel.lower[axis];
    if (!(widths[axis] > 0.0)) {
      throw std::invalid_argument("Nonconvex voxel must have positive width.");
    }
  }
  double const scale = std::max({widths[0], widths[1], widths[2]});
  data->plane_roundoff = arrangement_plane_roundoff_ulps *
                         std::numeric_limits<double>::epsilon() * scale;
  data->area_guard = tolerances.area_fraction * scale * scale;
  for (Triangle const& triangle : local_triangles) {
    if (ClipTriangleToVoxel(triangle, voxel, tolerances).vertices.empty()) {
      continue;
    }
    Plane const plane = TrianglePlane(triangle, voxel.lower);
    bool duplicate = false;
    for (Plane const& existing : data->planes) {
      if (SamePlane(existing, plane, data->plane_roundoff)) {
        duplicate = true;
        break;
      }
    }
    if (!duplicate) {
      data->planes.push_back(plane);
    }
  }
  data->cells.push_back({CubeFaces(widths), {}, {}});
  for (Plane const& plane : data->planes) {
    std::vector<Cell> next;
    for (Cell& cell : data->cells) {
      double minimum = std::numeric_limits<double>::max();
      double maximum = -std::numeric_limits<double>::max();
      for (Face const& face : cell.faces) {
        for (Point3 const& point : face) {
          double const distance = Distance(plane, point);
          minimum = std::min(minimum, distance);
          maximum = std::max(maximum, distance);
        }
      }
      if (minimum >= -data->plane_roundoff || maximum <= data->plane_roundoff) {
        cell.sides.push_back(minimum >= -data->plane_roundoff ? 1 : 0);
        next.push_back(std::move(cell));
        continue;
      }
      Cell positive{
          Clip(cell.faces, plane, true, data->plane_roundoff, data->area_guard),
          cell.sides,
          {}};
      Cell negative{Clip(cell.faces, plane, false, data->plane_roundoff,
                         data->area_guard),
                    std::move(cell.sides),
                    {}};
      positive.sides.push_back(1);
      negative.sides.push_back(0);
      positive.moment = PolyhedronMoment(positive.faces);
      negative.moment = PolyhedronMoment(negative.faces);
      next.push_back(std::move(positive));
      next.push_back(std::move(negative));
    }
    data->cells = std::move(next);
  }
  for (Cell& cell : data->cells) {
    cell.moment = PolyhedronMoment(cell.faces);
  }
  m_data = std::move(data);
}

NonconvexVoxelPartition::~NonconvexVoxelPartition() = default;

std::vector<Point3> NonconvexVoxelPartition::QueryPoints() const {
  std::vector<Point3> points;
  points.reserve(m_data->cells.size());
  for (Cell const& cell : m_data->cells) {
    Point3 point = Add(m_data->voxel.lower, InteriorPoint(cell.faces));
    // The mean is in the convex subcell interior. Move by one representable
    // step to avoid a ray that exactly follows a projected STL edge.
    point[1] = std::nextafter(point[1], m_data->voxel.upper[1]);
    point[2] = std::nextafter(point[2], m_data->voxel.lower[2]);
    points.push_back(point);
  }
  return points;
}

VoxelMaterialMoments
NonconvexVoxelPartition::Evaluate(std::vector<char> const& states) const {
  Data const& data = *m_data;
  if (states.size() != data.cells.size()) {
    throw std::invalid_argument(
        "Nonconvex voxel state count differs from its partition cells.");
  }
  for (char const state : states) {
    if (state != 0 && state != 1) {
      throw std::invalid_argument(
          "Nonconvex voxel has invalid material state.");
    }
  }
  std::vector<std::size_t> parent(data.cells.size());
  std::iota(parent.begin(), parent.end(), 0);
  auto root = [&](std::size_t index) {
    while (parent[index] != index) {
      index = parent[index] = parent[parent[index]];
    }
    return index;
  };
  auto connect = [&](std::size_t a, std::size_t b) {
    parent[root(a)] = root(b);
  };
  for (std::size_t first = 0; first < data.cells.size(); ++first) {
    if (states[first] != 0) {
      continue;
    }
    for (std::size_t second = first + 1; second < data.cells.size(); ++second) {
      if (states[second] != 0) {
        continue;
      }
      std::size_t const plane =
          NeighborPlane(data.cells[first], data.cells[second]);
      if (plane == data.planes.size()) {
        continue;
      }
      if (FaceAreaOnPlane(data.cells[first].faces, data.planes[plane],
                          data.plane_roundoff) > data.area_guard &&
          FaceAreaOnPlane(data.cells[second].faces, data.planes[plane],
                          data.plane_roundoff) > data.area_guard) {
        connect(first, second);
      }
    }
  }
  std::size_t fluid_components = 0;
  for (std::size_t cell = 0; cell < data.cells.size(); ++cell) {
    if (states[cell] == 0 && root(cell) == cell) {
      ++fluid_components;
    }
  }
  if (fluid_components > 1) {
    std::ostringstream message;
    message << "Nonconvex voxel at (" << data.voxel.lower[0] << ", "
            << data.voxel.lower[1] << ", " << data.voxel.lower[2] << ") has "
            << fluid_components
            << " disconnected fluid regions; refine the grid.";
    throw std::invalid_argument(message.str());
  }
  std::array<long double, 2> volumes{};
  std::array<std::array<long double, 3>, 2> first{};
  for (std::size_t index = 0; index < data.cells.size(); ++index) {
    int const material = states[index];
    double const volume = data.cells[index].moment.volume;
    volumes[material] += volume;
    for (int axis = 0; axis < 3; ++axis) {
      first[material][axis] += volume * data.cells[index].moment.centroid[axis];
    }
  }
  VoxelMaterialMoments result;
  std::array<VolumeMoment*, 2> const moments{&result.fluid, &result.solid};
  for (int material = 0; material < 2; ++material) {
    moments[material]->volume = static_cast<double>(volumes[material]);
    if (volumes[material] > 0.0L) {
      for (int axis = 0; axis < 3; ++axis) {
        moments[material]->centroid[axis] =
            data.voxel.lower[axis] +
            static_cast<double>(first[material][axis] / volumes[material]);
      }
    }
  }
  double const cell_volume = (data.voxel.upper[0] - data.voxel.lower[0]) *
                             (data.voxel.upper[1] - data.voxel.lower[1]) *
                             (data.voxel.upper[2] - data.voxel.lower[2]);
  double const guard = arrangement_volume_roundoff_ulps *
                       std::numeric_limits<double>::epsilon() * cell_volume;
  if (std::abs(result.fluid.volume + result.solid.volume - cell_volume) >
      guard) {
    throw std::runtime_error(
        "Nonconvex voxel partition does not conserve cell volume.");
  }
  return result;
}

std::vector<ConvexPolyhedron>
NonconvexVoxelPartition::FluidSubcells(std::vector<char> const& states) const {
  (void)Evaluate(states);
  std::vector<ConvexPolyhedron> fluid;
  for (std::size_t index = 0; index < states.size(); ++index) {
    if (states[index] == 0) {
      fluid.push_back(m_data->cells[index].faces);
      for (auto& face : fluid.back()) {
        for (Point3& point : face) {
          point = Add(point, m_data->voxel.lower);
        }
      }
    }
  }
  return fluid;
}

} // namespace lbm3d::preprocess
