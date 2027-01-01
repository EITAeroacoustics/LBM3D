#ifndef LBM3D_TESTS_PGRAM_SWEEP_H_
#define LBM3D_TESTS_PGRAM_SWEEP_H_
#include "PgramFlow.H"
#include <iostream>

namespace lbm3d::sliding::pgram::remap {
// Keep constant and linear fragment modes with the original S2 transport.
// An opposite beam sees the same centred coordinates, translated by q.
// Reorthogonalize in the volume inner product, skipping dependent columns
// (a planar beam, for example, has no third independent slope).
using Basis = amrex::GpuArray<double, 3>;
inline Host<Basis> affineModes(Layout const& plan) {
  Host<Basis> modes(plan.fragments.size());
  for (auto const& b : plan.beams) {
    for (int k = b.first; k < b.end; ++k) {
      auto d = plan.fragments[k].point - b.centre;
      modes[k] = {d.x, d.y, d.z};
    }
    for (int i = 0; i < 3; ++i) {
      for (int pass = 0; pass < 2; ++pass) {
        for (int j = -1; j < i; ++j) {
          double a = 0;
          for (int k = b.first; k < b.end; ++k)
            a += plan.fragments[k].volume * modes[k][i] *
                 (j < 0 ? 1. : modes[k][j]);
          a /= b.volume;
          for (int k = b.first; k < b.end; ++k)
            modes[k][i] -= a * (j < 0 ? 1. : modes[k][j]);
        }
      }
      double norm = 0;
      for (int k = b.first; k < b.end; ++k)
        norm += plan.fragments[k].volume * modes[k][i] * modes[k][i];
      norm = std::sqrt(norm / b.volume);
      double inv =
          norm > 128 * std::numeric_limits<double>::epsilon() ? 1. / norm : 0.;
      for (int k = b.first; k < b.end; ++k)
        modes[k][i] *= inv;
    }
  }
  return modes;
}

} // namespace lbm3d::sliding::pgram::remap

// Research only. Work in the common inner departure frame of two actual
// chordal prisms. A quarter turn permutes both sectors and Cartesian cells.
namespace lbm3d::sliding::pgram::sweep {
struct Point {
  double y, z;
};
struct Line {
  double y, z, d;
  AMREX_GPU_HOST_DEVICE double at(Point p) const {
    return y * p.y + z * p.z + d;
  }
};
AMREX_GPU_HOST_DEVICE inline double det(Point a, Point b, Point c) {
  return (b.y - a.y) * (c.z - a.z) - (b.z - a.z) * (c.y - a.y);
}
template <int N> struct Polygon {
  int n = 0;
  Point p[N];
  AMREX_GPU_HOST_DEVICE void push(Point a) {
    if (n && a.y == p[n - 1].y && a.z == p[n - 1].z)
      return;
    AMREX_ALWAYS_ASSERT(n < N);
    p[n++] = a;
  }
  // The input must not alias this polygon. Reuse alternating output
  // buffers when clipping a section against several consecutive planes.
  AMREX_GPU_HOST_DEVICE void clipFrom(Point const* input, int count, Line h) {
    n = 0;
    if (!count)
      return;
    Point a = input[count - 1];
    double u = h.at(a);
    for (int i = 0; i < count; ++i) {
      Point b = input[i];
      double v = h.at(b);
      if ((u > 0 && v < 0) || (u < 0 && v > 0)) {
        double t = u / (u - v);
        push({a.y + t * (b.y - a.y), a.z + t * (b.z - a.z)});
      }
      if (v >= 0)
        push(b);
      a = b;
      u = v;
    }
  }
  AMREX_GPU_HOST_DEVICE void cut(Line h) {
    if (!n)
      return;
    Polygon out;
    out.clipFrom(p, n, h);
    n = out.n;
    for (int i = 0; i < n; ++i)
      p[i] = out.p[i];
  }
};
struct Foot {
  Polygon<8> face{};
  Line time{};
  int q = 0;
  Point cell{};
  Line planes[12]{};
  int count = 0;
};

// At transverse position p the two possible departure slabs (indexed
// by 0 and 1) have lengths 1-t(p) and t(p). The latter belongs to
// the neighbour one axial lattice step upstream. Intersect in the same
// departure cell, so off-diagonal entries couple adjacent hit bands.
struct Common {
  double v[2][2]{};
};
// Reuse the native surface and its convex interior, including grazing
// flights that exit the other side before travelling one full link.
inline Foot footprint(RevolutionMesh const& mesh, int j, int q, Point cell) {
  auto const& panel = mesh.panels[j];
  auto n = panel.plane.normal, d = displacement(q);
  double dn = dot(n, d);
  AMREX_ALWAYS_ASSERT(dn > 0 && n.x == 0);
  auto a = panel.vertices[0], b = panel.vertices[1];
  Polygon<20> p;
  for (auto v : {a, b, b - d, a - d})
    p.push({v.y, v.z});
  Foot f{};
  for (int i = 0; i < 4; ++i) {
    Point u = p.p[i], v = p.p[(i + 1) % 4];
    f.planes[f.count++] = {u.z - v.z, v.y - u.y,
                           (v.z - u.z) * u.y - (v.y - u.y) * u.z};
  }
  auto trim = [&](Line line) {
    for (int t = 0; t < p.n; ++t)
      if (line.at(p.p[t]) < 0) {
        AMREX_ALWAYS_ASSERT(f.count < 12);
        f.planes[f.count++] = line;
        p.cut(line);
        break;
      }
  };
  for (int i = 0; i < mesh.count; ++i) {
    auto h = mesh.panels[i].plane;
    if (dot(h.normal, d) < 0)
      trim({-h.normal.y, -h.normal.z, h.offset});
  }
  trim({1, 0, .5 - cell.y});
  trim({-1, 0, .5 + cell.y});
  trim({0, 1, .5 - cell.z});
  trim({0, -1, .5 + cell.z});
  f.q = q;
  f.cell = cell;
  f.time = {-n.y / dn, -n.z / dn, panel.plane.offset / dn};
  for (int i = 0; i < p.n; ++i)
    f.face.push(p.p[i]);
  bool positive = false;
  for (int i = 2; i < f.face.n; ++i)
    positive |= det(f.face.p[0], f.face.p[i - 1], f.face.p[i]) > 0;
  if (!positive)
    f.face.n = 0;
  return f;
}

} // namespace lbm3d::sliding::pgram::sweep
#endif
