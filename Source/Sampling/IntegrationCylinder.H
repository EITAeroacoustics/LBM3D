#ifndef LBM3D_INTEGRATION_CYLINDER_H_
#define LBM3D_INTEGRATION_CYLINDER_H_
#include "IntegrationBox.H"

namespace lbm3d::surface {
// Reuse the structured shell's numbering. Only the axial coordinate is
// physical before projection. A shared rim avoids seams at both caps.
template <class Snap, class Project>
QuadSurface Cylinder(std::string const& id, Point center, int a, double radius,
                     double length, Point origin, Point dx, int level,
                     Snap snap, Project project) {
  int b = (a + 1) % 3, c = (a + 2) % 3;
  double quarter =
      std::ceil(std::acos(-1.) * .25 * radius / std::min(dx[b], dx[c]));
  if (!(quarter >= 1 && quarter < INT_MAX / 2 && length > 0))
    throw std::invalid_argument(id + " invalid cylinder dimensions");
  int n = 2 * int(quarter);
  Point lo{}, hi{};
  lo[a] = center[a] - .5 * length;
  hi[a] = center[a] + .5 * length;
  for (int d : {b, c}) {
    origin[d] = 0;
    dx[d] = 1;
    hi[d] = n;
  }
  auto out = IntegrationBox(id, lo, hi, origin, dx, level, snap).Describe();
  for (int d : {b, c}) {
    out.lower[d] = center[d] - radius;
    out.upper[d] = center[d] + radius;
  }
  std::ostringstream key;
  key << std::setprecision(17) << "cylinder-v1 " << a << " " << center[b] << " "
      << center[c] << " " << radius << " " << out.region_binding;
  out.region_binding = key.str();
  auto map = [=](Point x) {
    double u = (2 * x[b] - n) / n, v = (2 * x[c] - n) / n;
    double ring = std::max(std::abs(u), std::abs(v));
    double scale = ring > 0 ? radius * project(u / ring, v / ring) : 0.;
    x[b] = center[b] + u * scale;
    x[c] = center[c] + v * scale;
    return x;
  };
  out.node = [node = out.node, map](std::int64_t i) { return map(node(i)); };
  out.panel = [panel = out.panel, map](std::int64_t i) {
    Panel p = panel(i);
    for (auto& v : p.vertices)
      v = map(v);
    // Both triangles lie in one plane. Use their actual first moments
    // for the generally nonrectangular cap cells.
    Point area{}, moment{};
    double weight = 0;
    auto const& x = p.vertices[0];
    for (int j : {1, 2}) {
      Point u{}, v{}, cross{};
      for (int k = 0; k < 3; ++k) {
        u[k] = p.vertices[j][k] - x[k];
        v[k] = p.vertices[j + 1][k] - x[k];
      }
      for (int k = 0; k < 3; ++k) {
        int h = (k + 1) % 3, l = (k + 2) % 3;
        cross[k] = u[h] * v[l] - u[l] * v[h];
        area[k] += cross[k];
      }
      double w = std::hypot(cross[0], cross[1], cross[2]);
      weight += w;
      for (int k = 0; k < 3; ++k)
        moment[k] += w * ((u[k] + v[k]) / 3);
    }
    double norm = std::hypot(area[0], area[1], area[2]);
    p.area = norm * .5;
    if (!(p.area > 0 && std::isfinite(weight))) {
      p.area = 0;
      return p;
    }
    for (int k = 0; k < 3; ++k) {
      p.center[k] = x[k] + moment[k] / weight;
      p.normal[k] = area[k] / norm;
    }
    return p;
  };
  return out;
}
} // namespace lbm3d::surface
#endif
