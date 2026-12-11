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

} // namespace

bool NonadjacentTrianglesIntersect(Triangle const& a, Triangle const& b) {
  for (Point3 const& a_vertex : a.vertices) {
    for (Point3 const& b_vertex : b.vertices) {
      if (a_vertex == b_vertex) {
        return false;
      }
    }
  }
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

} // namespace lbm3d::preprocess
