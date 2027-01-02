#ifndef LBM3D_SLIDING_PGRAM_REVOLUTION_H_
#define LBM3D_SLIDING_PGRAM_REVOLUTION_H_

#include "Arc.H"
#include "Meridian.H"
#include "PgramGeometry.H"
#include <AMReX_Box.H>
#include <AMReX_BoxIterator.H>
#include <array>
#include <limits>

// Static, unit-lattice research geometry. The x axis goes through the
// origin. Both frames use the very same chordal surface in local coordinates.
namespace lbm3d::sliding::pgram {
enum class Phase { Start, Midpoint, Integrated };

inline RingPhase match(Phase rule, double angle, double step, int sectors) {
  double const units = sectors / (4 * Meridian::halfPi);
  if (!std::isfinite(angle) || !std::isfinite(step) || sectors < 3 ||
      std::abs(step) * units > 1)
    throw std::invalid_argument(
        "Pgram: invalid arc or step exceeds one sector");
  double const a = std::remainder(angle, 4 * Meridian::halfPi) * units;
  return phaseShift(a + (rule == Phase::Midpoint ? .5 * step * units : 0),
                    rule == Phase::Integrated ? step * units : 0);
}

struct Span {
  int sectors;
  RingPhase weights;
  struct Harmonic {
    double x, y, xx, xy;
  };
  Harmonic change[2][3]{};
  // Moments of one shared arc in each native frame. Split the time
  // integral where a moving end crosses a sector boundary. The overlap
  // width is linear on each leg. Six-point Gauss quadrature integrates
  // its first two circular harmonics. The state stays at collision time.
  Span(int count, Phase phase, double angle, double step)
      : sectors(count), weights(match(phase, angle, step, count)) {
    double const cycle = 4 * Meridian::halfPi, h = cycle / count;
    double const shift = std::remainder(angle, cycle);
    auto sinc = [](double a) { return a == 0 ? 1 : std::sin(a) / a; };
    double const s = sinc(.5 * h);
    for (int slot = 0; slot < 3; ++slot) {
      double const w = part(slot);
      if (w == 0)
        continue;
      double const other = h * (weights.base + slot) - shift;
      double cover = 0;
      auto sample = [&](double t, double q) {
        double const a = t * step;
        double const width = std::max(0., h - std::abs(other - a));
        double const weight = q * width / h;
        cover += weight;
        for (int side = 0; side < 2; ++side) {
          auto& c = change[side][slot];
          double const centre = .5 * (a + other) - (side ? 0. : other);
          double const k1 = weight * sinc(.5 * width) / s;
          // The second harmonic represents a whole-panel torque, not
          // the product of two separately averaged first harmonics.
          double const k2 = weight * sinc(width) / sinc(h);
          c.x += k1 * std::cos(centre);
          c.y += k1 * std::sin(centre);
          c.xx += k2 * std::cos(2 * centre);
          c.xy += k2 * std::sin(2 * centre);
        }
      };
      if (phase != Phase::Integrated || !step) {
        sample(phase == Phase::Start ? 0. : .5, 1.);
      } else {
        auto leg = [&](double lo, double hi) {
          double const a = .5 * (lo + hi), b = .5 * (hi - lo);
          for (double d : {-1., 1.}) {
            sample(a + d * b * .9324695142031521, b * .17132449237917035);
            sample(a + d * b * .6612093864662645, b * .3607615730481386);
            sample(a + d * b * .2386191860831969, b * .46791393457269105);
          }
        };
        double const start = std::min(0., step);
        double const crossing =
            (std::ceil((shift + start) / h) * h - shift) / step;
        if (crossing > 0 && crossing < 1) {
          leg(0., crossing);
          leg(crossing, 1.);
        } else
          leg(0., 1.);
      }
      if (!(w >= 0 && std::abs(cover - w) < 2.e-13))
        throw std::runtime_error("inconsistent time-integrated arc");
      if (!cover)
        continue;
      for (int side = 0; side < 2; ++side) {
        auto& c = change[side][slot];
        double const a = side && phase != Phase::Start ? .5 * step : 0.;
        double const b = phase == Phase::Integrated ? a : 0.;
        double const k2 = sinc(2 * b);
        c = {c.x / cover - sinc(b) * std::cos(a),
             c.y / cover - sinc(b) * std::sin(a),
             c.xx / cover - k2 * std::cos(2 * a),
             c.xy / cover - k2 * std::sin(2 * a)};
      }
    }
  }
  AMREX_GPU_HOST_DEVICE int peer(int f, int slot, int side) const {
    int const i = f % sectors;
    int j = i + (side ? 1 : -1) * (weights.base + slot);
    return f - i + (j + 2 * sectors) % sectors;
  }
  AMREX_GPU_HOST_DEVICE double part(int slot) const {
    return slot == 0   ? weights.left
           : slot == 2 ? weights.right
                       : 1 - weights.left - weights.right;
  }
};

// Flat interface element in native lattice coordinates. Both sides use
// identical geometry, reversing the normal for the exterior incidence.
struct Surfel {
  Face vertices;
  Plane plane;
  Vec centre;
  double area;
};

inline Surfel measureSurfel(Face face, Plane plane) {
  double area = 0;
  Vec centre{};
  for (std::size_t k = 2; k < face.size(); ++k) {
    double const part =
        .5 * std::abs(dot(plane.normal,
                          cross(face[k - 1] - face[0], face[k] - face[0])));
    area += part;
    centre = centre + (face[0] + face[k - 1] + face[k]) * (part / 3);
  }
  return {std::move(face), plane, area > 0 ? centre / area : Vec{}, area};
}

inline Vec displacement(int q) {
  return {double(d3q19::cx[q]), double(d3q19::cy[q]), double(d3q19::cz[q])};
}

inline Plane coordinate(int i, double value, int sign = 1) {
  Vec axis{double(i == 0), double(i == 1), double(i == 2)};
  return {axis * sign, value * sign};
}
inline Vec lower(amrex::IntVect const& iv) {
  return {double(iv[0]), double(iv[1]), double(iv[2])};
}

struct Bounds {
  Vec lo, hi;
  amrex::Box cells() const {
    using std::ceil;
    using std::floor;
    return {{int(floor(lo.x)), int(floor(lo.y)), int(floor(lo.z))},
            {int(ceil(hi.x)) - 1, int(ceil(hi.y)) - 1, int(ceil(hi.z)) - 1}};
  }
};

inline Bounds bounds(Polyhedron const& body) {
  Vec lo = body[0][0], hi = lo;
  for (auto const& face : body)
    for (Vec p : face) {
      lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
      hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }
  return {lo, hi};
}

// Cones of the same polygon pitch tile a closed convex approximation.
// The end disks use concentric radial bands, not duplicate support planes.
// Sharing the azimuthal vertices also avoids cracks at the two poles.
struct RingBand {
  int first, count;
  int phase = -1;
  AMREX_GPU_HOST_DEVICE int neighbour(int local, int from) const {
    return first + local * count / from;
  }
};

class RevolutionMesh {
  struct Strip {
    double lo, hi, slope, intercept;
  };
  Meridian meridian;
  std::vector<Strip> strips;
  std::vector<Vec> radial, edge;
  double apothem;
  int pole;

  // Work in lattice units. Target one cell along the mid-circle.
  // Nest sectors so a coarse outer edge is the exact list of finer chords.
  // Choose the nearest multiplicative pitch while retaining four quadrants.
  static int innerCount(int outer, double midRadius) {
    double target = 4 * Meridian::halfPi * midRadius;
    for (int factor : {2, 3, 5})
      if (outer % (4 * factor) == 0 &&
          target * std::sqrt(double(factor)) <= outer)
        return outer / factor;
    return outer;
  }

  void band(int patch, Meridian::Point a, Meridian::Point b, int width,
            int rim) {
    rings.push_back({int(panels.size()), width});
    int stride = count / width, step = count / rim;
    AMREX_ALWAYS_ASSERT(count % rim == 0 && rim % width == 0 &&
                        rim / width <= 5);
    double const dx = b.x - a.x, dr = b.r - a.r;
    if (patch == 0) {
      double const m = dr / dx * apothem;
      strips.push_back({a.x, b.x, m, a.r * apothem - a.x * m});
    }
    for (int j = 0; j < count; j += stride) {
      Vec u = edge[j], v = edge[(j + stride) % count];
      Vec const x{a.x, 0, 0}, y{b.x, 0, 0};
      Face face{x + u * a.r};
      if (a.r > 0)
        face.push_back(x + v * a.r);
      face.push_back(y + v * b.r);
      for (int offset = stride - step; offset > 0; offset -= step)
        face.push_back(y + edge[j + offset] * b.r);
      if (b.r > 0)
        face.push_back(y + u * b.r);
      Vec n = patch ? Vec{double(patch), 0, 0}
                    : radial[j] * dx - Vec{dr * apothem, 0, 0};
      n = n / std::sqrt(dot(n, n));
      double const offset = dot(n, face[0]);
      auto surfel = measureSurfel(std::move(face), {n, offset});
      if (!(surfel.area > 0))
        throw std::runtime_error("Pgram: zero area panel");
      panels.push_back(std::move(surfel));
    }
  }

public:
  int const count;
  std::vector<Surfel> panels;
  std::vector<RingBand> rings;

  int bands(int patch) const {
    if (!patch)
      return meridian.intervals(0) - 2 * (pole - 1);
    // A disk tile contained in a single tangential cell cannot distinguish
    // axial torque from the two transverse momenta. Span two radial cells
    // without changing the cap, its rim, or the angular partition.
    return std::max(
        1, int(std::floor(meridian.line(patch * meridian.radius) / 2)));
  }

  RevolutionMesh(Meridian m, int sectors, int extent = 1,
                 bool localRings = false)
      : meridian(m), pole(extent), count(sectors) {
    if (pole < 1 || pole > 4 ||
        (pole > 1 && ((!m.smooth() && m.shape != 5) || bands(0) < 3)))
      throw std::invalid_argument("invalid pole support");
    if (m.shape < 0 || m.shape > 5 || !(m.radius > 0) || count < 4 || count % 4)
      throw std::invalid_argument(
          "Pgram: unsupported meridian or sector count");
    double const pitch = 4 * Meridian::halfPi / count;
    apothem = std::cos(.5 * pitch);
    for (int j = 0; j < count; ++j) {
      double const a = j * pitch;
      radial.push_back({0, std::cos(a + pitch * .5), std::sin(a + pitch * .5)});
      // Snap the four axes exactly for cells touching a polygon vertex.
      if (j % (count / 4) == 0)
        edge.push_back({0, std::round(std::cos(a)), std::round(std::sin(a))});
      else
        edge.push_back({0, std::cos(a), std::sin(a)});
    }
    for (int patch : {0, -1, 1}) {
      if (patch && (m.smooth() || !m.shape || m.line(patch * m.radius) == 0))
        continue;
      int const n = bands(patch);
      auto section = [&](int i) {
        // A cone's side is a straight generator. Widening its end
        // strips leaves the rim, tip and concentric cap unchanged.
        if (patch)
          return m.point(patch, double(i) / n);
        // Unit-width cylinder bands share lattice planes exactly. Going via
        // i/n can put x=1 just below one and create a sliver across x=0
        // when the backward D3Q19 displacement is subtracted.
        if (m.shape == 2 && n == 2 * m.radius)
          return Meridian::Point{i - m.radius, m.radius, 0, 1};
        if (!i || i == n)
          return m.point(patch, i == 0 ? 0. : 1.);
        return m.point(patch, double(i + pole - 1) / (n + 2 * (pole - 1)));
      };
      std::vector<int> widths(n + 1, count);
      if (localRings && patch)
        for (int i = n - 2; i >= 0; --i)
          widths[i] =
              innerCount(widths[i + 1], .5 * (section(i).r + section(i + 1).r));
      for (int i = 0; i < n; ++i)
        band(patch, section(i), section(i + 1), widths[i], widths[i + 1]);
    }
  }

  // For a convex meridian only the strips meeting the x-range can
  // minimize r(x). For each strip reject inactive planes with an AABB
  // support bound. No global scan through a list of triangles.
  void inside(Polyhedron& body, Vec const* departure = nullptr,
              Moments* exterior = nullptr, Vec origin = {}) const {
    if (body.empty())
      return;
    auto cut = [&](Plane p) {
      p.offset = std::fma(-p.normal.x, origin.x, p.offset) -
                 (p.normal.y * origin.y + p.normal.z * origin.z);
      if (exterior)
        detail::peel(body, p, *exterior);
      else
        clip(body, p);
    };
    auto b = bounds(body);
    b.lo = b.lo + origin;
    b.hi = b.hi + origin;
    if (meridian.shape) {
      if (!departure || departure->x < 0)
        cut(coordinate(0, meridian.radius));
      if (!departure || departure->x > 0)
        cut(coordinate(0, -meridian.radius, -1));
    }
    Vec const mid = (b.lo + b.hi) * .5, extent = (b.hi - b.lo) * .5;
    auto first =
        std::lower_bound(strips.begin(), strips.end(), b.lo.x,
                         [](Strip const& a, double x) { return a.hi < x; });
    if (!meridian.shape)
      first = strips.begin();
    for (auto it = first;
         it != strips.end() && (!meridian.shape || it->lo <= b.hi.x); ++it) {
      auto const& s = *it;
      double const r =
          s.intercept + s.slope * mid.x - std::abs(s.slope) * extent.x;
      for (Vec u : radial) {
        if (body.empty())
          return;
        if (dot(u, mid) + std::abs(u.y) * extent.y + std::abs(u.z) * extent.z <=
            r)
          continue;
        u.x = -s.slope;
        // The base already lies inside every support plane. Only the
        // far end of this inward extrusion can intersect the opposite
        // wall. Never re-clip a panel by its own rounded plane equation.
        if (departure && dot(u, *departure) >= 0)
          continue;
        cut({u, s.intercept});
      }
      if (!meridian.smooth())
        break;
    }
  }

  Moments cell(amrex::IntVect iv, Moments* exterior = nullptr) const {
    auto lo = lower(iv);
    // An axial tangent or contact with the bounding cylinder has no
    // volume. Classify it before translating the support planes.
    Vec const c = lo + Vec{.5, .5, .5};
    double const y = std::max(0., std::abs(c.y) - .5);
    double const z = std::max(0., std::abs(c.z) - .5);
    double const radius = meridian.smooth() ? meridian.maxRadius()
                                            : std::max(meridian.line(lo.x),
                                                       meridian.line(lo.x + 1));
    if ((meridian.shape && std::abs(c.x) >= meridian.radius + .5) ||
        y * y + z * z >= radius * radius) {
      if (exterior)
        *exterior = {1, c};
      return {};
    }
    // Near the poles many nearly parallel support planes intersect
    // one cell. Clip in unit-cell coordinates to protect the small
    // differences accumulated when integrating the complementary cuts.
    auto body = box({}, {1, 1, 1});
    inside(body, nullptr, exterior, lo);
    if (exterior)
      *exterior = translated(*exterior, lo);
    return translated(moments(body), lo);
  }

  // Enumerate exactly those departure points that start inside and
  // end outside. Reverse the same pieces for exterior-to-interior.
  // A chord whose two endpoints are exterior has no collision inside:
  // its two crossings cancel in a transparent, force-free flight. This
  // endpoint reduction is not applicable to reflective walls.
  template <class F> void intersections(int id, int q, F emit) const {
    intersections(panels[id], q, emit);
  }
  template <class F>
  void intersections(Surfel const& panel, int q, F emit) const {
    Vec const d = displacement(q);
    if (dot(d, panel.plane.normal) <= 0)
      return;
    Face back = panel.vertices;
    for (Vec& p : back)
      p = p - d;
    Polyhedron polygon{panel.vertices, back};
    for (std::size_t k = 0; k < back.size(); ++k) {
      auto const next = (k + 1) % back.size();
      polygon.push_back(
          {back[k], back[next], panel.vertices[next], panel.vertices[k]});
    }
    inside(polygon, &d);
    if (polygon.empty())
      return;
    auto const cells = bounds(polygon).cells();
    for (amrex::BoxIterator it(cells); it.ok(); ++it) {
      Polyhedron fragment = polygon;
      for (int a = 0; a < 3; ++a) {
        clip(fragment, coordinate(a, it()[a], -1));
        clip(fragment, coordinate(a, it()[a] + 1));
      }
      auto const m = moments(fragment);
      if (m.volume > 0)
        emit(it(), m);
    }
  }
};
} // namespace lbm3d::sliding::pgram
#endif
