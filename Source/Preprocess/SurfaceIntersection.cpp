#include "SurfaceIntersection.H"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace lbm3d::preprocess {
namespace {

using WidePoint = std::array<long double, 3>;

WidePoint Subtract(WidePoint const& a, WidePoint const& b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

WidePoint Cross(WidePoint const& a, WidePoint const& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}

long double Dot(WidePoint const& a, WidePoint const& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

struct WideTriangle {
  std::array<WidePoint, 3> vertices;
  std::array<WidePoint, 3> edges;
  WidePoint normal;
};

WideTriangle Translate(Triangle const& triangle, WidePoint const& origin) {
  WideTriangle result{};
  for (int vertex = 0; vertex < 3; ++vertex) {
    for (int axis = 0; axis < 3; ++axis) {
      result.vertices[vertex][axis] =
          static_cast<long double>(triangle.vertices[vertex][axis]) -
          origin[axis];
    }
  }
  for (int edge = 0; edge < 3; ++edge) {
    result.edges[edge] =
        Subtract(result.vertices[(edge + 1) % 3], result.vertices[edge]);
  }
  result.normal = Cross(result.edges[0], result.edges[1]);
  return result;
}

bool Separated(WideTriangle const& a, WideTriangle const& b,
               WidePoint const& axis) {
  long double const axis_length_squared = Dot(axis, axis);
  if (axis_length_squared == 0.0L) {
    return false;
  }
  long double a_min = Dot(axis, a.vertices[0]);
  long double a_max = a_min;
  long double b_min = Dot(axis, b.vertices[0]);
  long double b_max = b_min;
  for (int vertex = 1; vertex < 3; ++vertex) {
    long double const a_projection = Dot(axis, a.vertices[vertex]);
    long double const b_projection = Dot(axis, b.vertices[vertex]);
    a_min = std::min(a_min, a_projection);
    a_max = std::max(a_max, a_projection);
    b_min = std::min(b_min, b_projection);
    b_max = std::max(b_max, b_projection);
  }
  long double const scale = std::max(
      {std::abs(a_min), std::abs(a_max), std::abs(b_min), std::abs(b_max)});
  long double const roundoff =
      64.0L * std::numeric_limits<long double>::epsilon() * scale;
  return a_max + roundoff < b_min || b_max + roundoff < a_min;
}

using Point2 = std::array<long double, 2>;

long double Cross2(Point2 const& a, Point2 const& b) {
  return a[0] * b[1] - a[1] * b[0];
}

Point2 Subtract2(Point2 const& a, Point2 const& b) {
  return {a[0] - b[0], a[1] - b[1]};
}

Point2 Project(WidePoint const& point, int omitted_axis) {
  return {point[(omitted_axis + 1) % 3], point[(omitted_axis + 2) % 3]};
}

long double Scale(WideTriangle const& a, WideTriangle const& b) {
  long double result = 0.0L;
  for (auto const& triangle : {a, b}) {
    for (WidePoint const& vertex : triangle.vertices) {
      for (long double const component : vertex) {
        result = std::max(result, std::abs(component));
      }
    }
  }
  return result;
}

bool OnSegment(Point2 const& point, Point2 const& first, Point2 const& last,
               long double tolerance) {
  Point2 const edge = Subtract2(last, first);
  Point2 const offset = Subtract2(point, first);
  long double const edge_length = std::hypot(edge[0], edge[1]);
  if (std::abs(Cross2(edge, offset)) > tolerance * edge_length) {
    return false;
  }
  long double const coordinate = edge[0] * offset[0] + edge[1] * offset[1];
  return coordinate >= -tolerance * edge_length &&
         coordinate <= edge_length * edge_length + tolerance * edge_length;
}

bool InsideTriangle(Point2 const& point, std::array<Point2, 3> const& triangle,
                    long double tolerance) {
  long double orientation = 0.0L;
  for (int edge = 0; edge < 3; ++edge) {
    Point2 const first = triangle[edge];
    Point2 const last = triangle[(edge + 1) % 3];
    Point2 const direction = Subtract2(last, first);
    long double const cross = Cross2(direction, Subtract2(point, first));
    long double const limit =
        tolerance * std::hypot(direction[0], direction[1]);
    if (cross > limit) {
      if (orientation < 0.0L) {
        return false;
      }
      orientation = 1.0L;
    } else if (cross < -limit) {
      if (orientation > 0.0L) {
        return false;
      }
      orientation = -1.0L;
    }
  }
  return true;
}

bool CoplanarOverlapBeyondShared(WideTriangle const& a, WideTriangle const& b,
                                 std::array<WidePoint, 3> const& shared,
                                 int shared_count, long double tolerance) {
  int omitted_axis = 0;
  for (int axis = 1; axis < 3; ++axis) {
    if (std::abs(a.normal[axis]) > std::abs(a.normal[omitted_axis])) {
      omitted_axis = axis;
    }
  }
  std::array<Point2, 3> left{};
  std::array<Point2, 3> right{};
  for (int vertex = 0; vertex < 3; ++vertex) {
    left[vertex] = Project(a.vertices[vertex], omitted_axis);
    right[vertex] = Project(b.vertices[vertex], omitted_axis);
  }
  auto outside_shared = [&](Point2 const& point) {
    if (shared_count == 1) {
      Point2 const delta = Subtract2(point, Project(shared[0], omitted_axis));
      return std::hypot(delta[0], delta[1]) > tolerance;
    }
    return !OnSegment(point, Project(shared[0], omitted_axis),
                      Project(shared[1], omitted_axis), tolerance);
  };
  for (int vertex = 0; vertex < 3; ++vertex) {
    if (InsideTriangle(left[vertex], right, tolerance) &&
        outside_shared(left[vertex])) {
      return true;
    }
    if (InsideTriangle(right[vertex], left, tolerance) &&
        outside_shared(right[vertex])) {
      return true;
    }
  }
  for (int left_edge = 0; left_edge < 3; ++left_edge) {
    Point2 const p = left[left_edge];
    Point2 const q = left[(left_edge + 1) % 3];
    Point2 const u = Subtract2(q, p);
    for (int right_edge = 0; right_edge < 3; ++right_edge) {
      Point2 const r = right[right_edge];
      Point2 const s = right[(right_edge + 1) % 3];
      Point2 const v = Subtract2(s, r);
      long double const denominator = Cross2(u, v);
      if (denominator == 0.0L) {
        for (Point2 const& endpoint : {p, q}) {
          if (OnSegment(endpoint, r, s, tolerance) &&
              outside_shared(endpoint)) {
            return true;
          }
        }
        for (Point2 const& endpoint : {r, s}) {
          if (OnSegment(endpoint, p, q, tolerance) &&
              outside_shared(endpoint)) {
            return true;
          }
        }
        continue;
      }
      Point2 const offset = Subtract2(r, p);
      long double const left_fraction = Cross2(offset, v) / denominator;
      long double const right_fraction = Cross2(offset, u) / denominator;
      if (left_fraction >= 0.0L && left_fraction <= 1.0L &&
          right_fraction >= 0.0L && right_fraction <= 1.0L &&
          outside_shared(
              {p[0] + left_fraction * u[0], p[1] + left_fraction * u[1]})) {
        return true;
      }
    }
  }
  return false;
}

std::array<long double, 2> PlaneSection(WideTriangle const& triangle,
                                        WideTriangle const& plane,
                                        WidePoint const& line,
                                        long double tolerance) {
  std::array<long double, 3> distances{};
  for (int vertex = 0; vertex < 3; ++vertex) {
    distances[vertex] = Dot(
        plane.normal, Subtract(triangle.vertices[vertex], plane.vertices[0]));
    if (std::abs(distances[vertex]) <= tolerance) {
      distances[vertex] = 0.0L;
    }
  }
  std::array<long double, 2> interval{std::numeric_limits<long double>::max(),
                                      -std::numeric_limits<long double>::max()};
  auto add = [&](WidePoint const& point) {
    long double const projection = Dot(line, point);
    interval[0] = std::min(interval[0], projection);
    interval[1] = std::max(interval[1], projection);
  };
  for (int vertex = 0; vertex < 3; ++vertex) {
    int const next = (vertex + 1) % 3;
    if (distances[vertex] == 0.0L) {
      add(triangle.vertices[vertex]);
    }
    if ((distances[vertex] < 0.0L && distances[next] > 0.0L) ||
        (distances[vertex] > 0.0L && distances[next] < 0.0L)) {
      long double const fraction =
          distances[vertex] / (distances[vertex] - distances[next]);
      WidePoint intersection{};
      for (int axis = 0; axis < 3; ++axis) {
        intersection[axis] = triangle.vertices[vertex][axis] +
                             fraction * triangle.edges[vertex][axis];
      }
      add(intersection);
    }
  }
  return interval;
}

bool TrianglesIntersect(Triangle const& a, Triangle const& b) {
  for (int axis = 0; axis < 3; ++axis) {
    auto a_bounds = std::minmax(
        {a.vertices[0][axis], a.vertices[1][axis], a.vertices[2][axis]});
    auto b_bounds = std::minmax(
        {b.vertices[0][axis], b.vertices[1][axis], b.vertices[2][axis]});
    if (a_bounds.second < b_bounds.first || b_bounds.second < a_bounds.first) {
      return false;
    }
  }

  WidePoint origin{};
  for (int axis = 0; axis < 3; ++axis) {
    origin[axis] = a.vertices[0][axis];
  }
  WideTriangle const left = Translate(a, origin);
  WideTriangle const right = Translate(b, origin);
  if (Separated(left, right, left.normal) ||
      Separated(left, right, right.normal)) {
    return false;
  }
  for (WidePoint const& a_edge : left.edges) {
    for (WidePoint const& b_edge : right.edges) {
      if (Separated(left, right, Cross(a_edge, b_edge))) {
        return false;
      }
    }
  }
  // Edge normals in the triangle planes resolve coplanar pairs. The usual
  // face normals and edge cross products are parallel to the common plane.
  for (WidePoint const& edge : left.edges) {
    if (Separated(left, right, Cross(left.normal, edge))) {
      return false;
    }
  }
  for (WidePoint const& edge : right.edges) {
    if (Separated(left, right, Cross(right.normal, edge))) {
      return false;
    }
  }
  return true;
}

} // namespace

bool TrianglesOverlapBeyondSharedBoundary(Triangle const& a,
                                          Triangle const& b) {
  std::array<WidePoint, 3> shared{};
  int shared_count = 0;
  for (Point3 const& a_vertex : a.vertices) {
    for (Point3 const& b_vertex : b.vertices) {
      if (a_vertex == b_vertex) {
        for (int axis = 0; axis < 3; ++axis) {
          shared[shared_count][axis] = a_vertex[axis];
        }
        ++shared_count;
      }
    }
  }
  if (shared_count == 0) {
    return TrianglesIntersect(a, b);
  }
  if (shared_count == 3) {
    return true;
  }
  WidePoint origin{};
  for (int axis = 0; axis < 3; ++axis) {
    origin[axis] = shared[0][axis];
  }
  WideTriangle const left = Translate(a, origin);
  WideTriangle const right = Translate(b, origin);
  for (int vertex = 0; vertex < shared_count; ++vertex) {
    shared[vertex] = Subtract(shared[vertex], origin);
  }
  long double const length_scale = Scale(left, right);
  long double const position_tolerance =
      64.0L * std::numeric_limits<long double>::epsilon() * length_scale;
  long double const plane_tolerance =
      position_tolerance * std::sqrt(Dot(left.normal, left.normal));
  bool coplanar = true;
  for (WidePoint const& vertex : right.vertices) {
    if (std::abs(Dot(left.normal, vertex)) > plane_tolerance) {
      coplanar = false;
    }
  }
  if (coplanar) {
    return CoplanarOverlapBeyondShared(left, right, shared, shared_count,
                                       position_tolerance);
  }
  if (shared_count == 2) {
    return false;
  }
  WidePoint const line = Cross(left.normal, right.normal);
  long double const line_length = std::sqrt(Dot(line, line));
  if (line_length == 0.0L) {
    return false;
  }
  WidePoint unit_line{};
  for (int axis = 0; axis < 3; ++axis) {
    unit_line[axis] = line[axis] / line_length;
  }
  long double const left_plane_tolerance =
      position_tolerance * std::sqrt(Dot(right.normal, right.normal));
  auto const left_interval =
      PlaneSection(left, right, unit_line, left_plane_tolerance);
  auto const right_interval =
      PlaneSection(right, left, unit_line, plane_tolerance);
  long double const start = std::max(left_interval[0], right_interval[0]);
  long double const end = std::min(left_interval[1], right_interval[1]);
  // Shared-vertex facets may meet at that vertex; any common segment extending
  // away from it is a self-intersection.
  return start <= end + position_tolerance &&
         (start < -position_tolerance || end > position_tolerance);
}

} // namespace lbm3d::preprocess
