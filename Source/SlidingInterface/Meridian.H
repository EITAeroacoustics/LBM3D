#ifndef LBM3D_SLIDING_MERIDIAN_H_
#define LBM3D_SLIDING_MERIDIAN_H_
#include "Transfer.H"
#include <algorithm>
#include <cmath>

namespace lbm3d::sliding {
// x and r are measured in lattice spacings from the centre and axis.
// One convex side, optionally closed by flat disks. Disk rims are separate
// endpoints on each patch, so their one-sided normals are never averaged.
struct Meridian {
  int shape; // 0 periodic, 1 sphere, 2 capped, 3 frustum, 4 spheroid, 5 cone
  Real radius;
  static constexpr Real halfPi = 1.57079632679489661923;
  AMREX_GPU_HOST_DEVICE bool smooth() const { return shape == 1 || shape == 4; }
  AMREX_GPU_HOST_DEVICE Real equator() const {
    return shape == 4 ? radius * 1.125 : radius;
  }
  AMREX_GPU_HOST_DEVICE Real slope() const {
    return shape == 3 ? .125 : shape == 5 ? -.5 : 0.;
  }
  AMREX_GPU_HOST_DEVICE Real line(Real x) const {
    return (shape == 5 ? .5 * radius : radius) + slope() * x;
  }
  Real maxRadius() const {
    return smooth() ? equator() : std::max(line(-radius), line(radius));
  }
  AMREX_GPU_HOST_DEVICE Real section(Real x) const {
    if (!shape)
      return radius;
    if (std::abs(x) >= radius)
      return 0;
    if (!smooth())
      return line(x);
    Real const r = std::sqrt(radius * radius - x * x);
    return shape == 1 ? r : 1.125 * r;
  }
  struct Point {
    Real x, r, nx, nr;
  };
  // Parametric coordinate in [0,1]. End disks run from axis to rim.
  Point point(int patch, Real t) const {
    if (patch)
      return {patch * radius, t * line(patch * radius), Real(patch), 0};
    if (smooth()) {
      if (t == 0 || t == 1) {
        Real const sign = t == 0 ? -1. : 1.;
        return {sign * radius, 0, sign, 0};
      }
      Real const a = halfPi * (2 * t - 1), s = std::sin(a), c = std::cos(a);
      Real const u = s / radius, v = c / equator(), m = std::hypot(u, v);
      return {radius * s, equator() * c, u / m, v / m};
    }
    Real const x = (2 * t - 1) * radius, m = std::hypot(1., slope());
    return {x, line(x), -slope() / m, 1 / m};
  }
  int intervals(int patch) const {
    Real const length = patch      ? line(patch * radius)
                        : smooth() ? 2 * halfPi * equator()
                                   : 2 * radius * std::hypot(1., slope());
    return int(std::ceil(length));
  }
};
} // namespace lbm3d::sliding
#endif
