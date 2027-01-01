#ifndef LBM3D_TESTS_PGRAM_ALL_H_
#define LBM3D_TESTS_PGRAM_ALL_H_
#include "PgramSweep.H"
#include <AMReX_GpuAtomic.H>
#include <cstdint>
#include <limits>
#include <map>
#include <tuple>

namespace lbm3d::sliding::pgram::all_volume {
using sweep::Line;
using sweep::Point;

// Coordinates p=(y,z), beta in [0,1] measured from the downstream
// axial cell face towards the upstream one. A ray occupies a convex
// footprint with two piecewise affine beta limits. Split those once,
// in the native frame, not during the time loop.
struct Piece {
  int lo, hi;
  int vertex, vertices, plane, planes;
  Point centre, half;
  double start, stop;
};
struct Tile {
  Point cell;
  double volume;
  int first, end, base, copies;
  short family, q;
  int mirror, sector;
  static constexpr int follower = -2;
  int mate = -1;  // slab 0 points at slab 1. -1 keeps the scalar walk.
  int origin = 0; // First column of the shared native slot origins.
};
struct Sector {
  double inner, halfWidth; // Inner chord distance and angular half-width.
  Point radial;
};
AMREX_GPU_HOST_DEVICE inline Point quarter(Point p, int t) {
  for (int i = 0; i < (t & 3); ++i)
    p = {-p.z, p.y};
  return p;
}
AMREX_GPU_HOST_DEVICE inline Line rotate(Line a, Point r) {
  return {r.y * a.y - r.z * a.z, r.z * a.y + r.y * a.z, a.d};
}
AMREX_GPU_HOST_DEVICE inline Line difference(Line a, Line b) {
  return {a.y - b.y, a.z - b.z, a.d - b.d};
}
// Triangle mean of max(h,0). A single positive vertex contributes a
// similar subtriangle. With one negative vertex integrate the positive
// quadrilateral as two triangles to avoid cancellation at grazing hits.
AMREX_GPU_HOST_DEVICE inline double positive(double x, double y, double z) {
  if (x > y) {
    double t = x;
    x = y;
    y = t;
  }
  if (z < x) {
    double t = x;
    x = z;
    z = t;
  }
  if (y > z) {
    double t = y;
    y = z;
    z = t;
  }
  if (z <= 0)
    return 0;
  if (x >= 0)
    return (x + y + z) / 3;
  if (y <= 0)
    return z / 3 * (z / (z - x)) * (z / (z - y));
  return ((y + z) * z - x * y * (y / (y - x))) / (3 * (z - x));
}
AMREX_GPU_HOST_DEVICE inline double mean(Line h, Point a, Point b, Point c) {
  return positive(h.at(a), h.at(b), h.at(c));
}

struct Geometry {
  Piece const* pieces;
  Point const* points;
  Line const* lines;
  int const* indices;

  AMREX_GPU_HOST_DEVICE static bool separated(Line top, Line bottom, Point mid,
                                              Point half) {
    Line h = difference(top, bottom);
    // Widen the rejection test for steep, nearly tangent planes.
    double scale = (std::abs(top.y) + std::abs(bottom.y) + std::abs(top.z) +
                    std::abs(bottom.z)) *
                       (std::abs(mid.y) + half.y + std::abs(mid.z) + half.z) +
                   std::abs(top.d) + std::abs(bottom.d);
    double pad = 1.e-12 + 32 * std::numeric_limits<double>::epsilon() * scale;
    return h.at(mid) + std::abs(h.y) * half.y + std::abs(h.z) * half.z < -pad;
  }

  template <bool screen, bool joined = false>
  AMREX_GPU_HOST_DEVICE double common(Piece const& a, Piece const& b, Point r,
                                      bool unit,
                                      sweep::Common* weights = nullptr) const {
    // Joined side slabs span all beta. Never apply a single slab's
    // axial rejection to its partner. Return the clipped area in that mode.
    // Reject disjoint axial intervals and transverse boxes in both
    // frames. Only the original half-spaces define the integration.
    if (!joined && (a.stop < b.start || b.stop < a.start))
      return 0;
    double dy = a.centre.y - (r.y * b.centre.y - r.z * b.centre.z);
    double dz = a.centre.z - (r.z * b.centre.y + r.y * b.centre.z);
    double c = std::abs(r.y), s = std::abs(r.z);
    if (std::abs(dy) > a.half.y + c * b.half.y + s * b.half.z ||
        std::abs(dz) > a.half.z + s * b.half.y + c * b.half.z ||
        std::abs(r.y * dy + r.z * dz) >
            b.half.y + c * a.half.y + s * a.half.z ||
        std::abs(r.y * dz - r.z * dy) > b.half.z + s * a.half.y + c * a.half.z)
      return 0;
    Line lo = rotate(lines[b.lo], r), hi = rotate(lines[b.hi], r);
    if constexpr (screen && !joined) {
      // On the intersection of the two padded transverse boxes both
      // upper-minus-lower gaps must be nonnegative somewhere. Their
      // affine maxima can reject a pair but never define the cut itself.
      if (!unit) {
        double hy = c * b.half.y + s * b.half.z,
               hz = s * b.half.y + c * b.half.z;
        double y0 = amrex::max(-a.half.y, -dy - hy),
               y1 = amrex::min(a.half.y, -dy + hy);
        double z0 = amrex::max(-a.half.z, -dz - hz),
               z1 = amrex::min(a.half.z, -dz + hz);
        Point mid{a.centre.y + .5 * (y0 + y1), a.centre.z + .5 * (z0 + z1)};
        Point half{.5 * (y1 - y0), .5 * (z1 - z0)};
        if (separated(lines[a.hi], lo, mid, half) ||
            separated(hi, lines[a.lo], mid, half))
          return 0;
      }
    }
    sweep::Polygon<32> work[2];
    Point const* p = points + a.vertex;
    int n = a.vertices;
    int next = 0;
    for (int k = 0; k < b.planes; ++k) {
      auto h = rotate(lines[indices[b.plane + k]], r);
      // The outward-padded box contains every intermediate polygon.
      // Only an actual cut may swap the two work buffers.
      if constexpr (screen) {
        double mid = h.at(a.centre);
        double half = std::abs(h.y) * a.half.y + std::abs(h.z) * a.half.z;
        if (mid < -half)
          return 0;
        if (mid > half)
          continue;
      }
      auto& dst = work[next];
      next ^= 1;
      dst.clipFrom(p, n, h);
      n = dst.n;
      if (n < 3)
        return 0;
      p = dst.p;
    }
    // Length of [a.lo,a.hi] intersect [lo,hi] as four positive parts.
    double total = 0;
    for (int i = 2; i < n; ++i) {
      Point x = p[0], y = p[i - 1], z = p[i];
      double area = .5 * amrex::max(0., sweep::det(x, y, z));
      if constexpr (joined) {
        total += area;
        // The four intersections of [t,1]/[0,t] with [u,1]/[0,u].
        // Keep the grazing terms (t-1)+ and (-u)+ of the scalar rule.
        Line t = lines[a.lo], one{0, 0, 1};
        double a0 = mean(difference(one, lo), x, y, z), b0 = mean(t, x, y, z);
        double d = mean(difference(t, lo), x, y, z);
        double e = mean(difference(t, one), x, y, z),
               g = mean(difference({}, lo), x, y, z);
        double h[2][2] = {{a0 - d + e, 1 - b0 - a0 + d},
                          {d - g - e, b0 - d + g}};
        for (int l = 0; l < 2; ++l)
          for (int m = 0; m < 2; ++m) {
            AMREX_ALWAYS_ASSERT(area * h[l][m] >= -1.e-12);
            weights->v[l][m] += area * amrex::max(0., h[l][m]);
          }
        continue;
      }
      if (unit) {
        total += area;
        continue;
      }
      double height = mean(difference(lines[a.hi], lo), x, y, z) -
                      mean(difference(lines[a.lo], lo), x, y, z) -
                      mean(difference(lines[a.hi], hi), x, y, z) +
                      mean(difference(lines[a.lo], hi), x, y, z);
      AMREX_ALWAYS_ASSERT(area * height >= -1.e-12);
      total += area * amrex::max(0., height);
    }
    return total;
  }
  template <bool screen>
  AMREX_GPU_HOST_DEVICE double overlap(Tile const& a, Tile const& b,
                                       Point r) const {
    constexpr auto cy = d3q19::cy, cz = d3q19::cz;
    bool unit = !a.family || (!cy[a.q] && !cz[a.q]);
    double volume = 0;
    for (int i = a.first; i < a.end; ++i)
      for (int j = b.first; j < b.end; ++j)
        volume += common<screen>(pieces[i], pieces[j], r, unit);
    return volume;
  }
};

struct Section {
  sweep::Polygon<32> poly{};
  std::vector<Line> lines;
  void trim(Line h) {
    for (int i = 0; i < poly.n; ++i)
      if (h.at(poly.p[i]) < 0) {
        lines.push_back(h);
        poly.cut(h);
        return;
      }
  }
};
struct Shapes {
  Host<Point> points;
  Host<Piece> pieces;
  Host<Line> lines;
  Host<int> indices;
  // The same grid and panel planes bound many pieces. Share only
  // exactly equal coefficients and keep the original clipping order.
  std::map<std::tuple<double, double, double>, int> lineIds;
  int intern(Line line) {
    auto [it, added] = lineIds.try_emplace(
        std::make_tuple(line.y, line.z, line.d), int(lines.size()));
    if (added)
      lines.push_back(line);
    return it->second;
  }
  Geometry view() const {
    return {pieces.data(), points.data(), lines.data(), indices.data()};
  }
  double append(Section const& section, Line lo, Line hi) {
    auto const& p = section.poly;
    double v = 0;
    Line h = difference(hi, lo);
    for (int i = 2; i < p.n; ++i) {
      Point a = p.p[0], b = p.p[i - 1], c = p.p[i];
      v += .5 * std::max(0., sweep::det(a, b, c)) * mean(h, a, b, c);
    }
    if (v > 0) {
      Point a = p.p[0], b = a;
      double start = 1., stop = 0.;
      for (int i = 0; i < p.n; ++i) {
        auto x = p.p[i];
        a.y = std::min(a.y, x.y);
        a.z = std::min(a.z, x.z);
        b.y = std::max(b.y, x.y);
        b.z = std::max(b.z, x.z);
        start = std::min(start, lo.at(x));
        stop = std::max(stop, hi.at(x));
      }
      // Linear extrema occur at vertices. Retain all half-spaces that
      // can touch this convex piece. Padding only widens the search.
      constexpr double padding = 1.e-12;
      int plane = int(indices.size());
      for (auto line : section.lines) {
        for (int i = 0; i < p.n; ++i)
          if (line.at(p.p[i]) <= padding) {
            indices.push_back(intern(line));
            break;
          }
      }
      pieces.push_back(
          {intern(lo),
           intern(hi),
           int(points.size()),
           p.n,
           plane,
           int(indices.size()) - plane,
           {.5 * (a.y + b.y), .5 * (a.z + b.z)},
           {.5 * (b.y - a.y) + padding, .5 * (b.z - a.z) + padding},
           start - padding,
           stop + padding});
      points.insert(points.end(), p.p, p.p + p.n);
    }
    return v;
  }
  double side(RevolutionMesh const& mesh, int j, int q, Point cell, int slab) {
    auto foot = sweep::footprint(mesh, j, q, cell);
    Section s;
    s.lines.assign(foot.planes, foot.planes + foot.count);
    for (int i = 0; i < foot.face.n; ++i)
      s.poly.push(foot.face.p[i]);
    Line zero{}, one{0, 0, 1};
    if (!d3q19::cx[q])
      return append(s, zero, one);
    return slab ? append(s, zero, foot.time) : append(s, foot.time, one);
  }
  double cap(RevolutionMesh const& mesh, int f, int q, Point cell) {
    Section s;
    double y = cell.y - .5, z = cell.z - .5;
    s.poly.push({y, z});
    s.poly.push({y + 1, z});
    s.poly.push({y + 1, z + 1});
    s.poly.push({y, z + 1});
    s.lines = {{1, 0, -y}, {-1, 0, y + 1}, {0, 1, -z}, {0, -1, z + 1}};
    Vec d = displacement(q);
    for (int j = 0; j < mesh.count; ++j) {
      auto h = mesh.panels[j].plane;
      if (dot(h.normal, d) < 0)
        s.trim({-h.normal.y, -h.normal.z, h.offset});
    }
    auto const& face = mesh.panels[f];
    auto const& v = face.vertices;
    std::vector<Line> lower{{0, 0, 0}}, upper{{0, 0, 1}};
    // The hit p + beta*d must be inside every chordal edge, including
    // the triangular tiles at the axis. Keep the original half-spaces.
    for (int i = 0; i < int(v.size()); ++i) {
      auto a = v[i], b = v[(i + 1) % v.size()];
      Line h{a.z - b.z, b.y - a.y, (b.z - a.z) * a.y - (b.y - a.y) * a.z};
      if (h.at({face.centre.y, face.centre.z}) < 0)
        h = difference({}, h);
      double k = h.y * d.y + h.z * d.z;
      if (k == 0)
        s.trim(h);
      else
        (k > 0 ? lower : upper).push_back({-h.y / k, -h.z / k, -h.d / k});
    }
    double sum = 0;
    for (auto a : lower)
      for (auto b : upper) {
        Section part = s;
        part.trim(difference(b, a));
        for (auto u : lower)
          part.trim(difference(a, u));
        for (auto u : upper)
          part.trim(difference(u, b));
        sum += append(part, a, b);
      }
    return sum;
  }
};

struct Bins {
  int extent;
  // Rotate the departure cell and direction into quadrant zero. A cell
  // with lower index j has centre j+1/2, so reflection maps j to -1-j.
  AMREX_GPU_HOST_DEVICE int canonical(int family, int q, int y, int z,
                                      int& turn) const {
    constexpr auto cy = d3q19::cy, cz = d3q19::cz;
    int u = cy[q], v = cz[q];
    turn = 0;
    if (z < 0) {
      y = -1 - y;
      z = -1 - z;
      u = -u;
      v = -v;
      turn = 2;
    }
    if (y < 0) {
      int t = y;
      y = z;
      z = -1 - t;
      t = u;
      u = v;
      v = -t;
      ++turn;
    }
    return ((9 * family + 3 * (1 + u) + (1 + v)) * extent + y) * extent + z;
  }

  AMREX_GPU_HOST_DEVICE int index(int family, int q, int y, int z) const {
    constexpr auto cy = d3q19::cy, cz = d3q19::cz;
    int code = 9 * family + 3 * (1 + cy[q]) + (1 + cz[q]);
    return index(code, y, z);
  }
  AMREX_GPU_HOST_DEVICE int index(int code, int y, int z) const {
    return (code * 2 * extent + y + extent) * 2 * extent + z + extent;
  }
};
inline int direction(int axial, Point p) {
  for (int q = 1; q < 19; ++q)
    if (d3q19::cx[q] == axial && d3q19::cy[q] == p.y && d3q19::cz[q] == p.z)
      return q;
  throw std::runtime_error("Invalid quarter-turn direction");
}

// Families are defined by departure cells, not by hit panels. The last
// layer includes BOTH side and cap hits. Hence 2->4 and 4->2 rim paths
// need neither special weights nor a separate search.
struct Plan {
  Shapes shapes;
  Host<Tile> tiles;
  Host<Sector> sectors;
  int fragments;
  Host<int> slots, starts, entries;
  Bins bins{};
  explicit Plan(Layout const& plan) {
    // An even number of sectors per quadrant keeps a diagonal D3Q19
    // velocity off the exactly tangent mid-normal of a side panel.
    int r = int(plan.profile.radius), n = plan.sectors;
    AMREX_ALWAYS_ASSERT(plan.profile.shape == 2 && r == plan.profile.radius &&
                        n % 8 == 0 && plan.owner == -1 &&
                        plan.grid.nx % 2 == 0 && plan.grid.ny % 2 == 0 &&
                        plan.grid.nz % 2 == 0);
    RevolutionMesh mesh(plan.profile, n, 1, !plan.phaseCounts.empty());
    AMREX_ALWAYS_ASSERT(mesh.bands(0) == 2 * r &&
                        mesh.bands(1) == mesh.bands(-1));

    fragments = int(plan.fragments.size());
    using Key = std::tuple<int, int, int, int, int, int>;
    std::map<Key, int> ids;
    Host<int> sectorId(mesh.panels.size(), -1);
    Host<int> reflectedFace(mesh.panels.size());
    for (auto const& ring : mesh.rings)
      for (int j = 0; j < ring.count / 4; ++j)
        reflectedFace[ring.first + j] = ring.first + ring.count / 4 - 1 - j;
    for (int f = 0; f < int(plan.patches.size()); ++f) {
      auto panel = plan.patches[f];
      auto ring = plan.rings[panel.ring];
      int width = ring.count / 4;
      int turn = (f - ring.first) / width, j = (f - ring.first) % width;
      bool cap = panel.ring >= 2 * r;
      int band = cap ? (panel.ring - 2 * r) % mesh.bands(1) : -1;
      int face = cap ? mesh.rings[2 * r + band].first + j : j;
      double pitch = 4 * Meridian::halfPi / ring.count;
      if (cap && sectorId[face] < 0) {
        sectorId[face] = int(sectors.size());
        sectors.push_back(
            {band * (r * std::cos(.5 * pitch) / mesh.bands(1)),
             .5 * pitch,
             {std::cos((j + .5) * pitch), std::sin((j + .5) * pitch)}});
      }
      for (int i = panel.first; i < panel.end; ++i) {
        auto b = plan.beams[i];
        auto d = displacement(b.q);
        int q = direction(d.x != 0, quarter({d.y, d.z}, 4 - turn));
        for (int k = b.first; k < b.end; ++k) {
          auto e = plan.fragments[k];
          auto x = plan.grid.centre(plan.nodes[e.inner].index);
          auto cell = quarter({x.y, x.z}, 4 - turn);
          int layer = int((d.x ? d.x : 1) * x.x + r - .5);
          int slab =
              cap ? 0
                  : (!d.x ? f / n - layer
                          : int(std::round((panel.centre.x - x.x) * d.x)));
          int family = !d.x ? 0 : (layer == 2 * r - 1 ? 2 : 1);
          AMREX_ALWAYS_ASSERT(layer >= 0 && layer < 2 * r &&
                              (!cap || family == 2));
          int copy =
              family == 0 ? layer : 2 * (family == 2 ? 0 : layer) + (d.x < 0);
          int copies =
              family == 0 ? 2 * r : (family == 1 ? 2 * (2 * r - 1) : 2);
          Key key{family, face, q, int(2 * cell.y), int(2 * cell.z), slab};
          auto [it, added] = ids.emplace(key, int(tiles.size()));
          if (added) {
            int begin = int(shapes.pieces.size());
            double v = 0;
            if (cap)
              v = shapes.cap(mesh, face, q, cell);
            else if (slab == 0 || (slab == 1 && d.x))
              v = shapes.side(mesh, j, q, cell, slab);
            tiles.push_back({cell, v, begin, int(shapes.pieces.size()),
                             int(slots.size()), copies, short(family), short(q),
                             -1, sectorId[face]});
            slots.resize(slots.size() + 4 * copies, -1);
          }
          auto const& t = tiles[it->second];
          auto& slot = slots[t.base + 4 * copy + turn];
          AMREX_ALWAYS_ASSERT(slot == -1 &&
                              std::abs(t.volume - e.volume) < 1.e-12);
          slot = k;
        }
      }
    }
    shapes.lineIds.clear();
    // Reflection J(y,z)=(z,y) satisfies J R J = inverse(R). Thus
    // |A intersect R B| = |J B intersect R J A|, with the SAME turn.
    // Missing or empty mirrors retain the original single-pair walk.
    for (auto const& [key, index] : ids) {
      auto [family, face, q, y, z, slab] = key;
      auto d = displacement(q);
      int reflected = reflectedFace[face];
      auto it = ids.find(
          {family, reflected, direction(int(d.x), {d.z, d.y}), z, y, slab});
      if (it != ids.end() && tiles[it->second].first != tiles[it->second].end &&
          tiles[index].first != tiles[index].end)
        tiles[index].mirror = it->second;
    }

    // Across the side, [t,1] and [0,t] use exactly the same footprint.
    // Only pair a complete family; otherwise keep the original walk.
    bool complete = true;
    for (auto const& [key, index] : ids) {
      auto [family, face, q, y, z, slab] = key;
      auto& a = tiles[index];
      if (family != 1 || a.first == a.end)
        continue;
      auto it = ids.find({1, face, q, y, z, 1 - slab});
      if ((slab != 0 && slab != 1) || it == ids.end() ||
          tiles[it->second].first == tiles[it->second].end || a.mirror < 0) {
        complete = false;
        break;
      }
      a.mate = slab ? Tile::follower : it->second;
    }
    if (!complete)
      for (auto& a : tiles)
        a.mate = -1;

    // Unit cells that overlap after rotation have centre separations
    // <= (1+sqrt(2))/2 per Cartesian component. A 3x3 stencil suffices
    // even at the pole, where a fixed sector stencil misses donors.
    bins = {r + 2};
    int width = 2 * bins.extent;
    std::vector<std::vector<int>> cells(27 * width * width);
    int nv = 0, np = 0;
    for (auto p : shapes.pieces) {
      nv = std::max(nv, p.vertices);
      np = std::max(np, p.planes);
    }
    AMREX_ALWAYS_ASSERT(nv + np <= 32);
    for (int i = 0; i < int(tiles.size()); ++i) {
      auto const& t = tiles[i];
      AMREX_ALWAYS_ASSERT(t.mirror < 0 || tiles[t.mirror].mirror == i);
      if (t.mate >= 0) {
        auto const& b = tiles[t.mate];
        AMREX_ALWAYS_ASSERT(t.end == t.first + 1 && b.end == b.first + 1 &&
                            shapes.pieces[t.first].lo ==
                                shapes.pieces[b.first].hi &&
                            tiles[t.mirror].mate == b.mirror);
      }
      for (int k = 0; k < 4 * t.copies; ++k)
        AMREX_ALWAYS_ASSERT(slots[t.base + k] >= 0 || t.volume < 1.e-12);
      if (t.first == t.end)
        continue;
      auto d = displacement(t.q);
      for (int j = 0; j < 4; ++j) {
        int q = direction(int(d.x), quarter({d.y, d.z}, j));
        Point p = quarter(t.cell, j);
        int id =
            bins.index(t.family, q, int(std::floor(p.y)), int(std::floor(p.z)));
        cells.at(id).push_back(4 * i + j);
      }
    }
    starts.push_back(0);
    for (auto const& cell : cells) {
      entries.insert(entries.end(), cell.begin(), cell.end());
      starts.push_back(int(entries.size()));
    }
  }
};

struct Pose {
  Point rotation;
  DirectionMap forward, inverse;
  int aligned;
  explicit Pose(double angle)
      : rotation{std::cos(angle), std::sin(angle)},
        forward(DirectionMap::make(-angle)), inverse{}, aligned(-1) {
    // Invert each direction permutation, retaining exactly the same
    // branch and floating-point share for the transpose.
    for (int q = 1; q < 19; ++q) {
      inverse.left[forward.left[q]] = q;
      inverse.right[forward.right[q]] = q;
    }
    if (std::remainder(angle, Meridian::halfPi) == 0)
      aligned =
          (4 + int(std::round(std::remainder(angle, 4 * Meridian::halfPi) /
                              Meridian::halfPi))) %
          4;
  }
};
// Each column identifies one axial copy and one quarter turn. Tiles
// sharing these columns tend to have nearby native fragment numbers,
// even though neither the layer stride nor the missing slots are regular.
struct Slots {
  using Delta = std::int16_t;
  static constexpr int missing = std::numeric_limits<Delta>::min();
  int const* base;
  Delta const* offsets;
  AMREX_GPU_HOST_DEVICE int operator()(Tile const& t, int k) const {
    if (!offsets)
      return base[t.base + k];
    int d = offsets[t.base + k];
    return d == missing ? -1 : base[t.origin + k] + d;
  }
};

struct View {
  Geometry geometry;
  Bins bins;
  Tile const* tiles;
  int const *starts, *entries;
  Slots slots;

  Sector const* sectors;
  int const* part;

  // A common departure (p,beta) hits the end disks at A and B with
  // B-A = beta * (R*dB-dA). Test the angular cones before the prisms.
  AMREX_GPU_HOST_DEVICE bool possible(Tile const& a, Tile const& b,
                                      Point r) const {
    if (a.sector < 0 || b.sector < 0)
      return true;
    constexpr auto cy = d3q19::cy, cz = d3q19::cz;
    auto const& x = sectors[a.sector];
    auto const& y = sectors[b.sector];
    Point u = x.radial, v{r.y * y.radial.y - r.z * y.radial.z,
                          r.y * y.radial.z + r.z * y.radial.y};
    double dy = r.y * cy[b.q] - r.z * cz[b.q] - cy[a.q],
           dz = r.y * cz[b.q] + r.z * cy[b.q] - cz[a.q];
    double dist = std::sqrt(dy * dy + dz * dz), h = x.halfWidth + y.halfWidth;
    double dot = u.y * v.y + u.z * v.z;
    double gap = 2 * (1 - dot);
    if (gap <= h * h + 1.e-12)
      return true;
    if (!cy[a.q] && !cz[a.q])
      return false;
    // Chord separation at the smaller inner apothem. Each actual
    // unit vector differs from its bisector by at most half a pitch.
    double radius = amrex::min(x.inner, y.inner);
    if (radius * (std::sqrt(gap) - h) > dist + 1.e-12)
      return false;
    // For separated sectors, A x B = A x (B-A) = B x (B-A). Divide
    // by |A| or |B| and bound the opposite radius by its inner apothem.
    // Bisector errors in the unit-vector cross product are at most h.
    double sine = u.y * v.z - u.z * v.y;
    if (std::abs(sine) <= h + 1.e-12)
      return true;
    double sign = sine > 0 ? 1. : -1.;
    double tol = amrex::max(x.halfWidth, y.halfWidth) * dist + 1.e-12;
    double arm = (std::abs(sine) - h);
    return sign * (u.y * dz - u.z * dy) + tol >= y.inner * arm &&
           sign * (v.y * dz - v.z * dy) + tol >= x.inner * arm;
  }

  // Visit one representative per reflected pair. A fixed pair is emitted once.
  // The unscreened scalar walk is the independent two-pass check.
  template <int width, bool screen, bool joined = false, class Emit>
  AMREX_GPU_HOST_DEVICE void batch(int i, int side, Pose const& pose, int entry,
                                   double share, Emit& emit, int piece) const {
    double w = 0;
    sweep::Common pairWeights;
    if (entry >= 0) {
      auto const& a = tiles[i];
      auto b = tiles[entry / 4];
      if constexpr (screen) {
        b.first = piece;
        b.end = piece + 1;
      }
      int turn = entry % 4;
      Point r = quarter(pose.rotation, side ? 4 - turn : turn);
      if constexpr (joined) {
        if (b.mate >= 0 && i <= b.mirror) {
          geometry.common<true, true>(geometry.pieces[a.first],
                                      geometry.pieces[piece], r, false,
                                      &pairWeights);
          for (auto& row : pairWeights.v)
            for (auto& v : row) {
              v *= share;
              w += v;
            }
        }
      } else if (!screen || ((a.mirror < 0 || b.mirror < 0 || i <= b.mirror) &&
                             possible(a, b, r)))
        w = share * (side ? geometry.overlap<screen>(b, a, r)
                          : geometry.overlap<screen>(a, b, r));
    }
#ifdef __CUDA_ARCH__
    if constexpr (width == 32) {
      unsigned mask = __ballot_sync(0xffffffffu, w > 0);
      while (mask) {
        int src = __ffs(mask) - 1;
        int pair = __shfl_sync(0xffffffffu, entry, src);
        if constexpr (joined) {
          sweep::Common block;
          for (int u = 0; u < 2; ++u)
            for (int v = 0; v < 2; ++v)
              block.v[u][v] =
                  __shfl_sync(0xffffffffu, pairWeights.v[u][v], src);
          emit.paired(pair / 4, pair % 4, block);
        } else {
          double weight = __shfl_sync(0xffffffffu, w, src);
          emit(pair / 4, pair % 4, weight);
        }
        mask &= mask - 1;
      }
      return;
    }
#endif
    if (w > 0) {
      if constexpr (joined)
        emit.paired(entry / 4, entry % 4, pairWeights);
      else
        emit(entry / 4, entry % 4, w);
    }
  }

  template <int width, bool screen, bool joined = false, class Emit>
  AMREX_GPU_HOST_DEVICE void visit(int i, int side, Pose const& pose,
                                   Emit& emit, int lane = 0) const {
    auto const& a = tiles[i];
    if (a.first == a.end)
      return;
    if (pose.aligned >= 0) {
      emit(i, (side ? pose.aligned : 4 - pose.aligned) & 3, a.volume);
      return;
    }
    auto const& dir = side ? pose.inverse : pose.forward;
    double c = pose.rotation.y, s = side ? pose.rotation.z : -pose.rotation.z;
    Point p{c * a.cell.y - s * a.cell.z, s * a.cell.y + c * a.cell.z};
    int iy = int(std::floor(p.y)), iz = int(std::floor(p.z));
    double extent = .5 * (1. + std::abs(c) + std::abs(s));
    int used = 0, entry = -1, piece = -1;
    double factor = 0;
    bool axial = dir.left[a.q] == dir.right[a.q];
    for (int branch = 0; branch < (axial ? 1 : 2); ++branch) {
      int q = branch ? dir.right[a.q] : dir.left[a.q];
      double u = pose.forward.fraction;
      double share = axial ? 1. : (branch ? u : 1. - u);
      if (!share)
        continue;
      for (int y = iy - 1; y <= iy + 1; ++y)
        for (int z = iz - 1; z <= iz + 1; ++z) {
          if (y < -bins.extent || y >= bins.extent || z < -bins.extent ||
              z >= bins.extent)
            continue;
          double dy = p.y - (y + .5), dz = p.z - (z + .5);
          if (std::abs(dy) > extent || std::abs(dz) > extent ||
              std::abs(c * dy + s * dz) > extent ||
              std::abs(c * dz - s * dy) > extent)
            continue;
          int turn = 0;
          int id = screen ? bins.canonical(a.family, q, y, z, turn)
                          : bins.index(a.family, q, y, z);
          // Carry an unfinished batch across cells and direction branches.
          for (int k = starts[id]; k < starts[id + 1];) {
            int take = amrex::min(width - used, starts[id + 1] - k);
            if (lane >= used && lane < used + take) {
              entry = entries[k + lane - used];
              if constexpr (screen) {
                entry = (entry & ~3) + ((entry + turn) & 3);
                piece = part[k + lane - used];
              }
              factor = share;
            }
            used += take;
            k += take;
            if (used == width) {
              batch<width, screen, joined>(i, side, pose, entry, factor, emit,
                                           piece);
              used = 0;
              entry = -1;
            }
          }
        }
    }
    if (used)
      batch<width, screen, joined>(i, side, pose, entry, factor, emit, piece);
  }
};

// Two FP64 ticket pairs fit in a macro state. Access actual members:
// aliasing State storage as a Ticket array would not be valid C++.
struct Inbox {
  State* data;
  static std::size_t size(std::size_t n) { return n / 2 + n % 2; }
  AMREX_GPU_HOST_DEVICE double& operator()(int k, int side) const {
    auto& v = data[k / 2];
    return (k & 1) ? (side ? v.z : v.y) : (side ? v.x : v.r);
  }
};

// Reflected pairs also update other forward rows, so both components
// require atomic accumulation. Aligned permutations already visit every
// row directly; never reflect those a second time.
struct Accumulate {
  View view;
  int i;
  Ticket const* source;
  Inbox received;
  int lane, stride;
  bool reflect;
  AMREX_GPU_HOST_DEVICE void operator()(int j, int turn, double weight) const {
    add(i, j, turn, weight);
    if (!reflect)
      return;
    int mi = view.tiles[i].mirror, mj = view.tiles[j].mirror;
    if (mi >= 0 && mj >= 0 && i < mj)
      add(mj, mi, turn, weight);
  }
  AMREX_GPU_HOST_DEVICE void paired(int j, int turn,
                                    sweep::Common const& w) const {
    auto const& a = view.tiles[i];
    auto const& b = view.tiles[j];
    // Reflection exchanges the two slab indices. A self-mirror block
    // already includes both off-diagonal entries.
    block(i, j, turn, w);
    if (i < b.mirror) {
      sweep::Common transpose{{{w.v[0][0], w.v[1][0]}, {w.v[0][1], w.v[1][1]}}};
      block(b.mirror, a.mirror, turn, transpose);
    }
  }
  AMREX_GPU_HOST_DEVICE void block(int row, int j, int turn,
                                   sweep::Common const& w) const {
    auto const& a = view.tiles[row];
    auto const& b = view.tiles[j];
    auto const& c = view.tiles[a.mate];
    auto const& d = view.tiles[b.mate];
    for (int k = lane; k < 4 * a.copies; k += stride) {
      int l = (k & ~3) + ((k + turn) & 3);
      int x = view.slots(a, k), y = view.slots(c, k);
      int r = view.slots(b, l), s = view.slots(d, l);
      // Gather both columns and their transpose before the atomic adds.
      // Missing native slots contribute zero in both directions.
      double X = x < 0 ? 0 : source[x].amount[0],
             Y = y < 0 ? 0 : source[y].amount[0];
      double R = r < 0 ? 0 : source[r].amount[1],
             S = s < 0 ? 0 : source[s].amount[1];
      if (x >= 0)
        amrex::HostDevice::Atomic::Add(&received(x, 0),
                                       w.v[0][0] * R + w.v[0][1] * S);
      if (y >= 0)
        amrex::HostDevice::Atomic::Add(&received(y, 0),
                                       w.v[1][0] * R + w.v[1][1] * S);
      if (r >= 0)
        amrex::HostDevice::Atomic::Add(&received(r, 1),
                                       w.v[0][0] * X + w.v[1][0] * Y);
      if (s >= 0)
        amrex::HostDevice::Atomic::Add(&received(s, 1),
                                       w.v[0][1] * X + w.v[1][1] * Y);
    }
  }
  AMREX_GPU_HOST_DEVICE void add(int row, int j, int turn,
                                 double weight) const {
    auto const& a = view.tiles[row];
    auto const& b = view.tiles[j];
    for (int k = lane; k < 4 * a.copies; k += stride) {
      int dst = view.slots(a, k);
      int src = view.slots(b, (k & ~3) + ((k + turn) & 3));
      if (dst >= 0 && src >= 0) {
        amrex::HostDevice::Atomic::Add(&received(dst, 0),
                                       weight * source[src].amount[1]);
        amrex::HostDevice::Atomic::Add(&received(src, 1),
                                       weight * source[dst].amount[0]);
      }
    }
  }
};
struct Storage {
  Bins bins{};
  Device<Point> points;
  Device<Line> lines;
  Device<int> indices;
  Device<Piece> pieces;
  Device<Tile> tiles;
  Device<Sector> sectors;
  int fragments = 0;
  Device<int> slots, starts, entries, part;
  Device<Slots::Delta> offsets;

  void setupSlots(Plan const& plan) {
    Host<Tile> rows = plan.tiles;
    Host<Slots::Delta> delta(plan.slots.size());
    Host<int> base;
    int current[3] = {-1, -1, -1};
    for (auto& t : rows) {
      int& start = current[t.family];
      int n = 4 * t.copies;
      auto const* native = plan.slots.data() + t.base;
      // Restart a group on overflow, including across the cylinder rim.
      // Never truncate a real fragment or give it the missing-slot code.
      if (start >= 0)
        for (int k = 0; k < n; ++k)
          if (native[k] >= 0 && base[start + k] >= 0 &&
              std::abs(native[k] - base[start + k]) >
                  std::numeric_limits<Slots::Delta>::max()) {
            start = -1;
            break;
          }
      if (start < 0) {
        if ((base.size() + n) * sizeof(int) +
                delta.size() * sizeof(Slots::Delta) >=
            plan.slots.size() * sizeof(int)) {
          tiles = upload(plan.tiles);
          slots = upload(plan.slots);
          return;
        }
        start = int(base.size());
        base.resize(base.size() + n, -1);
      }
      t.origin = start;
      for (int k = 0; k < n; ++k) {
        int& b = base[start + k];
        if (b < 0)
          b = native[k];
        delta[t.base + k] =
            Slots::Delta(native[k] < 0 ? Slots::missing : native[k] - b);
      }
    }
    tiles = upload(rows);
    slots = upload(base);
    offsets = upload(delta);
  }
  std::size_t slotBytes() const {
    return slots.capacity() * sizeof(int) +
           offsets.capacity() * sizeof(Slots::Delta);
  }

  void setup(Plan const& plan) {
    bins = plan.bins;
    points = upload(plan.shapes.points);
    lines = upload(plan.shapes.lines);
    indices = upload(plan.shapes.indices);
    pieces = upload(plan.shapes.pieces);
    setupSlots(plan);
    sectors = upload(plan.sectors);
    fragments = plan.fragments;
    // The scalar reference keeps all four quadrants. Keep only the
    // positive quadrant on device and restore the turn during lookup.
    // Each entry assigns one convex piece of B to a lane. Summation
    // over A stays local. Mirror partners use the same partial volume.
    Host<int> begin{0}, rows, parts;
    int e = bins.extent;
    for (int code = 0; code < 27; ++code)
      for (int y = 0; y < e; ++y)
        for (int z = 0; z < e; ++z) {
          int id = bins.index(code, y, z);
          for (int k = plan.starts[id]; k < plan.starts[id + 1]; ++k) {
            auto const& t = plan.tiles[plan.entries[k] / 4];
            for (int a = t.first; a < t.end; ++a) {
              rows.push_back(plan.entries[k]);
              parts.push_back(a);
            }
          }
          begin.push_back(int(rows.size()));
        }
    AMREX_ALWAYS_ASSERT(parts.size() == plan.shapes.pieces.size());
    part = upload(parts);
    starts = upload(begin);
    entries = upload(rows);
  }
  std::size_t bytes() const {
    return part.capacity() * sizeof(int) + sectors.capacity() * sizeof(Sector) +
           points.capacity() * sizeof(Point) + lines.capacity() * sizeof(Line) +
           pieces.capacity() * sizeof(Piece) + tiles.capacity() * sizeof(Tile) +
           slotBytes() +
           (indices.capacity() + starts.capacity() + entries.capacity()) *
               sizeof(int);
  }
  void gather(double angle, Ticket const* source, Inbox received) const {
    AMREX_ALWAYS_ASSERT(source && received.data);
    Pose pose(angle);
    View view{{pieces.data(), points.data(), lines.data(), indices.data()},
              bins,
              tiles.data(),
              starts.data(),
              entries.data(),
              {slots.data(), offsets.empty() ? nullptr : offsets.data()},
              sectors.data(),
              part.data()};
#ifdef AMREX_USE_CUDA
    constexpr int width = amrex::Gpu::Device::warp_size;
    static_assert(width == 32);
#else
    constexpr int width = 1;
#endif
    // Clear both components in a preceding launch on the same stream.
    // Clearing inside a row could erase a concurrent transpose update.
    amrex::ParallelFor(
        int(Inbox::size(fragments)),
        [=] AMREX_GPU_DEVICE(int k) noexcept { received.data[k] = {}; });
    amrex::ParallelFor<128>(
        width * int(tiles.size()), [=] AMREX_GPU_DEVICE(int id) noexcept {
          int row = id / width, lane = id % width;
          Accumulate sum{view, row,   source,          received,
                         lane, width, pose.aligned < 0};
          if (pose.aligned < 0 && view.tiles[row].mate != -1) {
            if (view.tiles[row].mate >= 0)
              view.visit<width, true, true>(row, 0, pose, sum, lane);
          } else
            view.visit<width, true>(row, 0, pose, sum, lane);
        });
  }
};
} // namespace lbm3d::sliding::pgram::all_volume
#endif
