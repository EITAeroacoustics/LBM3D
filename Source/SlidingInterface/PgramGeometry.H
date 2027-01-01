#ifndef LBM3D_SLIDING_PGRAM_GEOMETRY_H_
#define LBM3D_SLIDING_PGRAM_GEOMETRY_H_

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

// Host reference for static convex facets. Coordinates, displacement and
// moments use one common Cartesian frame. No lattice or AMReX state is read.
namespace lbm3d::sliding::pgram {
struct Vec {
  double x = 0, y = 0, z = 0;
};
inline Vec operator+(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec operator-(Vec a, Vec b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec operator*(Vec a, double k) { return {a.x * k, a.y * k, a.z * k}; }
inline Vec operator*(double k, Vec a) { return a * k; }
inline Vec operator/(Vec a, double k) { return {a.x / k, a.y / k, a.z / k}; }
inline double dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec cross(Vec a, Vec b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

struct Plane {
  Vec normal; // Outward. Interior satisfies normal . x <= offset.
  double offset;
  double value(Vec x) const { return dot(normal, x) - offset; }
};
struct Moments {
  double volume = 0;
  Vec first{}; // Integral of absolute position, not a centroid.
  Moments& operator+=(Moments b) {
    volume += b.volume;
    first = first + b.first;
    return *this;
  }
};
inline Moments translated(Moments a, Vec d) {
  return {a.volume, a.first + d * a.volume};
}

using Face = std::vector<Vec>;
using Polyhedron = std::vector<Face>; // Closed, convex, cyclic face vertices.

inline Polyhedron box(Vec lo, Vec hi) {
  if (!(lo.x < hi.x && lo.y < hi.y && lo.z < hi.z))
    throw std::invalid_argument("Pgram: empty box");
  Vec const a{hi.x, lo.y, lo.z}, b{hi.x, hi.y, lo.z}, c{lo.x, hi.y, lo.z};
  Vec const e{lo.x, lo.y, hi.z}, f{hi.x, lo.y, hi.z}, g{lo.x, hi.y, hi.z};
  return {{lo, c, b, a}, {e, f, hi, g}, {lo, a, f, e},
          {a, b, hi, f}, {b, c, g, hi}, {c, lo, e, g}};
}

// Clip each polygon and close the cut. Traverse shared edges from the
// interior end in both adjacent faces so the crossing is bit-identical.
// No absolute cut tolerance: a small but positive fluid sliver counts.
inline void clip(Polyhedron& body, Plane p) {
  // Shared ridges can be reached by two independent constructions.
  // Bound dot/offset cancellation, otherwise an already existing face
  // can be closed a second time. No grid-sized geometric tolerance.
  auto distance = [&](Vec x) {
    double const value = p.value(x);
    double const scale = std::abs(p.normal.x * x.x) +
                         std::abs(p.normal.y * x.y) +
                         std::abs(p.normal.z * x.z) + std::abs(p.offset);
    return std::abs(value) <= 8 * std::numeric_limits<double>::epsilon() * scale
               ? 0.
               : value;
  };
  bool inside = false, outside = false;
  for (auto const& face : body)
    for (Vec x : face) {
      double const h = distance(x);
      inside |= h < 0;
      outside |= h > 0;
    }
  if (!outside)
    return;
  if (!inside) {
    body.clear();
    return;
  }

  Face cap;
  Polyhedron kept;
  auto record = [&](Vec x) {
    for (Vec y : cap)
      if (x.x == y.x && x.y == y.y && x.z == y.z)
        return;
    cap.push_back(x);
  };
  for (auto const& face : body) {
    if (face.empty())
      continue;
    Face next;
    Vec a = face.back();
    double ha = distance(a);
    for (Vec b : face) {
      double const hb = distance(b);
      if ((ha < 0 && hb > 0) || (ha > 0 && hb < 0)) {
        Vec const u = ha < 0 ? a : b, v = ha < 0 ? b : a;
        double const left = std::abs(std::min(ha, hb));
        double const right = std::max(ha, hb);
        Vec const q = left <= right ? u + (v - u) * (left / (left + right))
                                    : v + (u - v) * (right / (left + right));
        next.push_back(q);
        record(q);
      }
      if (hb <= 0)
        next.push_back(b);
      if (hb == 0)
        record(b);
      a = b;
      ha = hb;
    }
    if (next.size() >= 3)
      kept.push_back(std::move(next));
  }
  if (cap.size() >= 3) {
    Vec centre{};
    for (Vec x : cap)
      centre = centre + (x - cap.front());
    centre = cap.front() + centre / double(cap.size());
    Vec const n = p.normal / std::sqrt(dot(p.normal, p.normal));
    Vec const u = cross(n, std::abs(n.x) < .75 ? Vec{1, 0, 0} : Vec{0, 1, 0});
    Vec const v = cross(n, u);
    auto angle = [&](Vec x) {
      return std::atan2(dot(x - centre, v), dot(x - centre, u));
    };
    std::sort(cap.begin(), cap.end(),
              [&](Vec a, Vec b) { return angle(a) < angle(b); });
    kept.push_back(std::move(cap));
  }
  body.swap(kept);
}

// A fan from any vertex partitions a convex body into tetrahedra.
// Accumulate moments relative to that vertex before translating them.
inline Moments moments(Polyhedron const& body) {
  if (body.empty())
    return {};
  Vec const origin = body.front().front();
  Moments sum;
  for (auto const& face : body) {
    Vec const a = face.front() - origin;
    for (std::size_t j = 2; j < face.size(); ++j) {
      Vec const b = face[j - 1] - origin, c = face[j] - origin;
      double const v = std::abs(dot(a, cross(b, c))) / 6;
      sum += {v, (a + b + c) * (.25 * v)};
    }
  }
  return translated(sum, origin);
}

struct Sweep {
  Moments fluid, direct;
  std::vector<Moments> hit;   // First encounter in [0,1], indexed by plane.
  std::vector<Moments> twice; // Subset of hit, never an additional source.
};

namespace detail {
inline Plane reverse(Plane p) { return {p.normal * -1, -p.offset}; }
inline Plane atEnd(Plane p, Vec d) {
  return {p.normal, p.offset - dot(p.normal, d)};
}
// Test q at x + t*d where t = -p(x)/(p.normal . d).
// Scale by a positive factor to avoid division by a grazing speed.
inline Plane atHit(Plane p, Plane q, Vec d) {
  double const s = dot(p.normal, d);
  double const a = std::abs(s), b = dot(q.normal, d) * (s < 0 ? -1 : 1);
  return {q.normal * a - p.normal * b, q.offset * a - p.offset * b};
}
inline void peel(Polyhedron& part, Plane q, Moments& removed) {
  if (part.empty())
    return;
  Polyhedron other = part;
  clip(other, reverse(q));
  removed += moments(other);
  clip(part, q);
}
} // namespace detail

// All measures refer to departure points. For the target row call with
// -d on its own cell. Use one plane per supporting face, including caps.
// Multiple coplanar patches need a separate partition of the hit polygon.
inline Sweep split(Polyhedron const& cell, std::vector<Plane> const& facets,
                   Vec d) {
  Sweep out;
  out.hit.resize(facets.size());
  out.twice.resize(facets.size());
  Polyhedron fluid = cell;
  for (Plane p : facets)
    clip(fluid, p);
  out.fluid = moments(fluid);
  Polyhedron direct = fluid;
  for (std::size_t i = 0; i < facets.size(); ++i) {
    Plane const p = facets[i];
    if (dot(p.normal, d) <= 0 || fluid.empty())
      continue;
    Plane const end = detail::atEnd(p, d);
    clip(direct, end);
    Polyhedron part = fluid;
    clip(part, detail::reverse(end));
    // End beyond p is not sufficient near a rim: all the other
    // half-spaces must still contain the ray at the first crossing.
    for (std::size_t j = 0; j < facets.size() && !part.empty(); ++j)
      if (i != j && dot(facets[j].normal, d) > 0)
        clip(part, detail::atHit(p, facets[j], d));
    out.hit[i] = moments(part);
  }
  out.direct = moments(direct);
  return out;
}

// Complement of a convex solid. A line may enter and leave within one
// step even if both endpoints lie outside. twice flags the affected mass
// for a downstream time-resolved treatment; this is not a two-hop solver.
inline Sweep splitExterior(Polyhedron const& cell,
                           std::vector<Plane> const& facets, Vec d) {
  Sweep out;
  out.hit.resize(facets.size());
  out.twice.resize(facets.size());
  Polyhedron inside = cell, candidates = cell;
  for (Plane p : facets) {
    detail::peel(inside, p, out.fluid);
    // An inward plane must be satisfied at the end; every other plane
    // must be satisfied at the start for there to be any intersection.
    detail::peel(candidates, dot(p.normal, d) < 0 ? detail::atEnd(p, d) : p,
                 out.direct);
  }
  for (std::size_t i = 0; i < facets.size(); ++i) {
    Plane const p = facets[i];
    if (dot(p.normal, d) >= 0 || candidates.empty())
      continue;
    Polyhedron part = candidates;
    clip(part, detail::reverse(p));
    // The last inward plane to become satisfied determines the entry.
    for (std::size_t j = 0; j < facets.size() && !part.empty(); ++j)
      if (i != j && dot(facets[j].normal, d) < 0)
        clip(part, detail::atHit(p, facets[j], d));
    // A ray leaving through another plane before this entry misses the
    // solid entirely. Count these disjoint pieces as direct transport.
    for (Plane q : facets)
      if (dot(q.normal, d) > 0)
        detail::peel(part, detail::atHit(p, q, d), out.direct);
    out.hit[i] = moments(part);
    for (Plane q : facets)
      if (dot(q.normal, d) > 0)
        detail::peel(part, detail::atEnd(q, d), out.twice[i]);
  }
  return out;
}
} // namespace lbm3d::sliding::pgram
#endif
