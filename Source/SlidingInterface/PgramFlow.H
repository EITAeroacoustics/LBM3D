#ifndef LBM3D_SLIDING_PGRAM_FLOW_H_
#define LBM3D_SLIDING_PGRAM_FLOW_H_

#include "PgramCollision.H"
#include "PgramLayout.H"
#include "PgramStress.H"
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_Algorithm.H>
#include <limits>

// Matched grids, co-located or one native domain per rank. For variable
// relaxation retain the six post-collision stresses in the native basis of each
// grid.
namespace lbm3d::sliding::pgram {
struct State {
  double r = 0, x = 0, y = 0, z = 0;
  AMREX_GPU_HOST_DEVICE State operator+(State b) const {
    return {r + b.r, x + b.x, y + b.y, z + b.z};
  }
  AMREX_GPU_HOST_DEVICE State operator-(State b) const {
    return {r - b.r, x - b.x, y - b.y, z - b.z};
  }
  AMREX_GPU_HOST_DEVICE State operator*(double s) const {
    return {r * s, x * s, y * s, z * s};
  }
  AMREX_GPU_HOST_DEVICE double norm() const {
    return amrex::max(amrex::max(std::abs(r), std::abs(x)),
                      amrex::max(std::abs(y), std::abs(z)));
  }
};

struct Gradient {
  State x, y, z;
  AMREX_GPU_HOST_DEVICE State shift(Vec v) const {
    return x * v.x + y * v.y + z * v.z;
  }
  AMREX_GPU_HOST_DEVICE Gradient world(Pose p) const {
    return {x, y * p.c - z * p.s, y * p.s + z * p.c};
  }
};

struct Frame {
  Pose before, after;
  AMREX_GPU_HOST_DEVICE Vec world(Vec p) const {
    auto yz = before.rotate({p.y, p.z});
    return {p.x, yz.y, yz.z};
  }
};

struct Jet {
  State value;
  Gradient derivative;
};
// A convex Surfel has at most one incoming beam in each antipodal
// pair. The mask distinguishes the two directions and empty grazes.
struct Incident {
  double mean[9]{};
  unsigned mask = 0;

  // On a flat disk the pure y and z pairs are tangent. Neither sign
  // carries an incident packet. Leave both pairs masked out when using
  // these two entries for the disk's tangential stress correction.
  AMREX_GPU_HOST_DEVICE void setDiskStress(YZ d) {
    static_assert(d3q19::cy[3] == 1 && d3q19::cz[5] == 1 && d3q19::cx[3] == 0 &&
                  d3q19::cx[4] == 0 && d3q19::cx[5] == 0 && d3q19::cx[6] == 0);
    AMREX_ALWAYS_ASSERT(!(has(3) || has(4) || has(5) || has(6)));
    mean[1] = d.y;
    mean[2] = d.z;
  }
  AMREX_GPU_HOST_DEVICE YZ diskStress() const { return {mean[1], mean[2]}; }
  AMREX_GPU_HOST_DEVICE void set(int q, double v) {
    mean[(q - 1) / 2] = v;
    mask |= 1u << q;
  }
  AMREX_GPU_HOST_DEVICE bool has(int q) const {
    return (mask & (1u << q)) != 0;
  }
  AMREX_GPU_HOST_DEVICE double get(int q) const {
    return has(q) ? mean[(q - 1) / 2] : 0.;
  }
};

// Only the residual beyond the affine equilibrium and stress is
// interpolated between lattice symmetries. This is an experimental
// closure, independent of the projected area split between surfels.
struct DirectionMap {
  unsigned char left[19]{}, right[19]{};
  double fraction = 0;
  static DirectionMap make(double angle) {
    constexpr auto cx = d3q19::cx, cy = d3q19::cy, cz = d3q19::cz;
    DirectionMap table{};
    double const turns =
        std::remainder(angle, 4 * Meridian::halfPi) / Meridian::halfPi;
    int const shift = int(std::floor(turns));
    table.fraction = turns - shift;
    for (int q = 1; q < 19; ++q) {
      AMREX_ALWAYS_ASSERT(d3q19::opposite[q] == 1 + ((q - 1) ^ 1));
      int y = cy[q], z = cz[q];
      for (int k = 0; k < (shift + 4) % 4; ++k) {
        int const old = y;
        y = -z;
        z = old;
      }
      for (int j = 1; j < 19; ++j)
        if (cx[j] == cx[q]) {
          if (cy[j] == y && cz[j] == z)
            table.left[q] = j;
          if (cy[j] == -z && cz[j] == y)
            table.right[q] = j;
        }
      AMREX_ALWAYS_ASSERT(table.left[q] && table.right[q]);
    }
    return table;
  }
  AMREX_GPU_HOST_DEVICE double read(Incident const& a, int q) const {
    // A missing outgoing ray is not a measurement of zero. Use only
    // incident donors with positive interpolation weight.
    if (left[q] == right[q] || fraction == 0 || !a.has(right[q]))
      return a.get(left[q]);
    if (!a.has(left[q]))
      return a.get(right[q]);
    return (1 - fraction) * a.get(left[q]) + fraction * a.get(right[q]);
  }
};
struct Ticket {
  double amount[2];
};

// Quantity carried by one unit of mass. The grid centre specifies the AA
// slot's lever arm. The fluid centroid, used for spatial reconstruction,
// is distinct. Always use the next pose when reading back a streamed link.
struct Column {
  double a[5];
  AMREX_GPU_HOST_DEVICE double dot5(Column b) const {
    double s = 0;
    for (int i = 0; i < 5; ++i)
      s += a[i] * b.a[i];
    return s;
  }
  AMREX_GPU_HOST_DEVICE void add(double w, Column b) {
    for (int i = 0; i < 5; ++i)
      a[i] += w * b.a[i];
  }
};

AMREX_GPU_HOST_DEVICE inline Column column(Pose p, Vec x, int q) {
  auto b = arrival(p, {x.y, x.z}, q);
  return {{1, b.x, b.y, b.z, b.l}};
}
AMREX_GPU_HOST_DEVICE inline Vec shift(Vec p, int q) {
  constexpr auto x = d3q19::cx, y = d3q19::cy, z = d3q19::cz;
  return {p.x + x[q], p.y + y[q], p.z + z[q]};
}
AMREX_GPU_HOST_DEVICE inline Vec delta(Vec p, Vec r) {
  return {p.x - r.x, p.y - r.y, p.z - r.z};
}
AMREX_GPU_HOST_DEVICE inline lbm3d::Moments native(State v, Vec r, Pose p) {
  double const rho = 1 + v.r;
  auto u = p.toLocal({v.y / rho, v.z / rho}, {r.y, r.z});
  return {rho, v.x / rho, u.y, u.z};
}

// Exact equilibrium cancellation, including the reference-frame velocity.
// This is a fixed unit density at rest in the lab for every experiment,
// not a field supplied by the manufactured solution.
AMREX_GPU_HOST_DEVICE inline double population(State v, Vec r, Pose p, int q) {
  auto m = native(v, r, p);
  return post(m, {r.y, r.z}, p, q) - post(native({}, r, p), {r.y, r.z}, p, q);
}

// Directional derivative of the same third-order equilibrium and Guo
// half impulse at fixed lattice position. It is linear in the integrated
// first moment, so the subvolumes and their complement sum to zero.
AMREX_GPU_HOST_DEVICE inline double tangent(State u, State d, Vec r, Pose p,
                                            int q) {
  constexpr auto x = d3q19::cx, y = d3q19::cy, z = d3q19::cz;
  auto m = native(u, r, p);
  double const a = d.r / m.rho;
  auto const v = p.inverse({d.y - a * u.y, d.z - a * u.z});
  double const vx = (d.x - a * u.x) / m.rho, vy = v.y / m.rho, vz = v.z / m.rho;
  double const cu = x[q] * m.ux + y[q] * m.uy + z[q] * m.uz;
  double const dc = x[q] * vx + y[q] * vy + z[q] * vz;
  double const uu = m.ux * m.ux + m.uy * m.uy + m.uz * m.uz;
  double const uv = m.ux * vx + m.uy * vy + m.uz * vz;
  double const projection =
      (3 + 9 * cu + 13.5 * cu * cu - 4.5 * uu) * dc - (3 + 9 * cu) * uv;
  auto const f = p.force(m, {r.y, r.z});
  double const fy = 2 * m.rho * p.tangent * vz,
               fz = -2 * m.rho * p.tangent * vy;
  double const cf = y[q] * f[1] + z[q] * f[2], df = y[q] * fy + z[q] * fz;
  double const duF = vy * f[1] + vz * f[2] + m.uy * fy + m.uz * fz;
  return a * post(m, {r.y, r.z}, p, q) +
         weight(q) * (m.rho * projection +
                      .5 * (3 * (df - duF) + 9 * (dc * cf + cu * df)));
}

struct System {
  Column flux{};
  double gram[5][5]{};
  AMREX_GPU_HOST_DEVICE void accumulate(Column direction, double w) {
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j <= i; ++j)
        gram[i][j] += w * direction.a[i] * direction.a[j];
  }
};

// Solve the five extensive constraints of one overlapping patch pair.
// Keep all operations local. A singular pair cannot be fixed by a global
// adjustment and must not silently fall back to a wall.
AMREX_GPU_HOST_DEVICE inline Column joint(System const& a, System const& b,
                                          int* failure) {
  double l[5][5]{};
  Column x = a.flux;
  x.add(1, b.flux);
  for (int i = 0; i < 5; ++i) {
    for (int j = 0; j <= i; ++j) {
      double v = a.gram[i][j] + b.gram[i][j];
      for (int k = 0; k < j; ++k)
        v -= l[i][k] * l[j][k];
      if (i == j) {
        if (!(v > 1.e-13 * l[0][0] * l[0][0])) {
          amrex::Gpu::Atomic::CAS(failure, 0, 1);
          return {};
        }
        l[i][i] = std::sqrt(v);
      } else {
        l[i][j] = v / l[j][j];
        x.a[i] -= l[i][j] * x.a[j];
      }
    }
    x.a[i] /= l[i][i];
  }
  for (int i = 4; i >= 0; --i) {
    for (int j = i + 1; j < 5; ++j)
      x.a[i] -= x.a[j] * l[j][i];
    x.a[i] /= l[i][i];
  }
  return x;
}

AMREX_GPU_DEVICE inline double defect(System const&, System const&, Column);
// Only sites in a surface incidence row need a fluid centroid and
// fractional volume on the GPU. Full sites use the grid centre.
struct Site {
  static constexpr int covered = -2; // Noncolliding storage for wall links.
  int index, side, band, stress;
};
struct Cut {
  Vec position;
  double volume;
};
// Geometry of the existing periodic lever primitive. A shared ridge has
// opposite orientations on its incident panels.
AMREX_GPU_HOST_DEVICE inline double ridgeWeight(Ridge const& h, int q) {
  constexpr auto x = d3q19::cx, y = d3q19::cy, z = d3q19::cz;
  return (y[q] ? 0 : (h.yx * x[q] + h.yz * z[q]) * z[q]) -
         (z[q] ? 0 : (h.zx * y[q] + h.zy * x[q]) * y[q]);
}
// Response of the discrete axial lever to a local affine stress.
// Components are indexed in the native basis of the two identical grids.
struct Lever {
  Stress a[3]{};
  void add(double w, Lever const& b) {
    for (int j = 0; j < 3; ++j)
      a[j].add(w, b.a[j]);
  }
  void include(Vec d, int q, double w) {
    auto c = displacement(q);
    Stress h{c.x * c.x - 1. / 3, c.y * c.y - 1. / 3, c.z * c.z - 1. / 3,
             2 * c.x * c.y,      2 * c.x * c.z,      2 * c.y * c.z};
    // The two opposite populations contribute their even part at
    // the link midpoint, twice the second Hermite coefficient.
    double const f = 9 * weight(q) * w;
    a[0].add(d.x * f, h);
    a[1].add(d.y * f, h);
    a[2].add(d.z * f, h);
  }
  AMREX_GPU_DEVICE double apply(TensorJet const& t, Pose p) const {
    auto u = t.rotate({p.c, -p.s});
    auto product = [](Stress x, Stress y) {
      return x.xx * y.xx + x.yy * y.yy + x.zz * y.zz + x.xy * y.xy +
             x.xz * y.xz + x.yz * y.yz;
    };
    return product(a[0], u.dx) + product(a[1], u.dy) + product(a[2], u.dz);
  }
};
// Pairwise area-weighted redistribution of fixed geometry. A panel has at
// most four neighbours, so one pass retains at least 1/5 of its own value.
inline Lever leverDifference(Lever const& a, Lever const& b, double areaA,
                             double areaB) {
  double const k = .2 * std::min(areaA, areaB);
  Lever d{};
  d.add(k / areaA, a);
  d.add(-k / areaB, b);
  return d;
}
// Static geometry only. Same-ring edges carry the non-axisymmetric
// part of the grid response with opposite signs on adjacent surfels.
inline void ringLevers(Layout const& plan, Host<Lever>& local,
                       Host<Lever>& faces) {
  // For a ring with equal sectors solve F_j - F_{j-1} = L_j - mean(L).
  // The additive constant minimizes the squared edge norm.
  int const bands = int(plan.rings.size());

  // Preserve the affine response shared by a ring in its own cylindrical
  // coordinates. A dual symmetric tensor stores doubled off-diagonals.
  auto rotate = [](Lever v, lbm3d::sliding::YZ p) {
    for (auto& a : v.a) {
      a.xy *= .5;
      a.xz *= .5;
      a.yz *= .5;
    }
    TensorJet t{{}, v.a[0], v.a[1], v.a[2]};
    auto b = t.rotate(p);
    Lever u{{b.dx, b.dy, b.dz}};
    for (auto& a : u.a) {
      a.xy *= 2.;
      a.xz *= 2.;
      a.yz *= 2.;
    }
    return u;
  };

  auto axis = [&](int j, double s) {
    auto p = plan.patches[j].centre;
    double r = std::hypot(p.y, p.z);
    AMREX_ALWAYS_ASSERT(r > 0.);
    return lbm3d::sliding::YZ{p.y / r, s * p.z / r};
  };

  Host<Lever> commonByBand(bands);
  Host<double> area(bands);
  for (int k = 0; k < bands; ++k) {
    int const i = plan.rings[k].first, n = plan.rings[k].count;
    auto const a = plan.patches[i].area;
    area[k] = std::sqrt(dot(a, a));
    Lever common{};
    for (int j = 0; j < n; ++j)
      common.add(1. / n, rotate(local[i + j], axis(i + j, -1)));
    for (int j = 0; j < n; ++j)
      local[i + j].add(-1., rotate(common, axis(i + j, 1)));
    // Work per unit azimuth, in outer-sector units.
    double scale = double(n) / plan.sectors;
    commonByBand[k].add(scale, common);
    area[k] *= scale;
    Lever avg{}, flux{}, mean{};
    for (int j = 0; j < n; ++j)
      avg.add(1. / n, local[i + j]);
    for (int j = 0; j < n; ++j) {
      flux.add(1, local[i + j]);
      flux.add(-1, avg);
      local[i + j] = flux;
      mean.add(1. / n, flux);
    }
    for (int j = 0; j < n; ++j) {
      int const next = i + (j + 1) % n;
      int count = 0;
      for (auto k : plan.patches[i + j].edge)
        if (k) {
          auto const& h = plan.ridges[std::abs(k) - 1];
          if ((k > 0 ? h.b : h.a) != next)
            continue;
          ++count;
          auto& face = faces[std::abs(k) - 1];
          face.add(k > 0 ? 1 : -1, local[i + j]);
          face.add(k > 0 ? -1 : 1, mean);
        }
      AMREX_ALWAYS_ASSERT(count == 1);
    }
  }
  Host<Lever> next(bands), meridian(bands);
  // The shared response is axisymmetric. Move its coefficients only along
  // the generating curve, with no flux at a pole. Use one meridian.
  for (int pass = 0; pass < plan.sectors; ++pass) {
    next = commonByBand;
    for (int a = 0; a < bands; ++a) {
      int const b = plan.patches[plan.patches[plan.rings[a].first].next].ring;
      if (a == b)
        continue;
      auto const d =
          leverDifference(commonByBand[a], commonByBand[b], area[a], area[b]);
      meridian[a].add(1., d);
      next[a].add(-1., d);
      next[b].add(1., d);
    }
    commonByBand.swap(next);
  }
  for (int i = 0; i < int(plan.ridges.size()); ++i) {
    auto const& h = plan.ridges[i];
    auto const& a = plan.patches[h.a];
    auto const& b = plan.patches[h.b];
    if (a.ring == b.ring)
      continue;
    bool forward = plan.patches[a.next].ring == b.ring;
    AMREX_ALWAYS_ASSERT(forward || plan.patches[b.next].ring == a.ring);
    // Rotate on the finer subedge and deliver it once with opposite signs.
    int na = plan.rings[a.ring].count, nb = plan.rings[b.ring].count;
    int fine = na == nb ? (forward ? h.a : h.b) : (na > nb ? h.a : h.b);
    faces[i].add((forward ? 1. : -1.) * plan.sectors / std::max(na, nb),
                 rotate(meridian[forward ? a.ring : b.ring], axis(fine, 1)));
  }
}
inline Host<Lever> leverEdges(Layout const& plan, bool byRing = false) {
  if (plan.patches.empty())
    return {};
  Host<Lever> local(plan.patches.size()), faces(plan.ridges.size());
  for (int f = 0; f < int(plan.patches.size()); ++f) {
    auto const& p = plan.patches[f];
    auto link = [&](Vec x, Vec centre, int q, double volume) {
      auto c = displacement(q);
      auto d = delta(centre, p.centre);
      local[f].include(delta(x + c * .5, p.centre), q,
                       volume * (d.y * c.z - d.z * c.y));
    };
    for (int j = p.first; j < p.end; ++j) {
      auto const& b = plan.beams[j];
      for (int i = b.first; i < b.end; ++i) {
        auto e = plan.fragments[i];
        int const src = e.inner >= 0 ? plan.nodes[e.inner].index
                                     : plan.grid.move(plan.nodes[e.outer].index,
                                                      d3q19::opposite[b.q]);
        link(e.point, plan.grid.centre(src), b.q, e.volume);
      }
    }
    for (int j = plan.starts[f]; j < plan.starts[f + 1]; ++j) {
      int k = plan.incidents[j];
      auto const& h = plan.chords[std::abs(k) - 1];
      link(h.point, plan.grid.centre(h.sourceIndex), h.q,
           k > 0 ? h.volume : -h.volume);
    }
    for (int k : p.edge)
      if (k) {
        auto const& h = plan.ridges[std::abs(k) - 1];
        for (int q = 1; q < 19; ++q) {
          if (q > d3q19::opposite[q])
            continue;
          double const w = ridgeWeight(h, q);
          local[f].include(delta(h.middle, p.centre), q, k > 0 ? -w : w);
        }
      }
  }
  if (byRing) {
    ringLevers(plan, local, faces);
    return faces;
  }
  // Separate lattice-scale lever variation from smooth physical torque.
  // Diffuse only static coefficients, never solution data. Each edge
  // carries a single antisymmetric flux. With at most four neighbours,
  // 1/5 leaves at least 1/5 of each value in its own panel. One sweep
  // per sector gives a smoothing length O(sqrt(R)) in lattice units,
  // vanishing relative to the interface radius on refinement.
  Host<double> area;
  for (auto& p : plan.patches)
    area.push_back(std::sqrt(dot(p.area, p.area)));
  Host<Lever> next = local;
  for (int pass = 0; pass < plan.sectors; ++pass) {
    next = local;
    for (int i = 0; i < int(plan.ridges.size()); ++i) {
      auto const& h = plan.ridges[i];
      auto const d =
          leverDifference(local[h.a], local[h.b], area[h.a], area[h.b]);
      faces[i].add(1, d);
      next[h.a].add(-1, d);
      next[h.b].add(1, d);
    }
    local.swap(next);
  }
  return faces;
}
struct Exchange {
  int tick;
  double* outgoing;
  int count;
  bool reversed;
  double mix;
  Grid grid;
  Scatter method;
  int trace;
  int* failure;
  Span span;
  Frame poseAt[2];
  Site const* nodes;
  Cut const* cuts;
  int const* lookup;
  int stride;
  Patch const* patches;
  Beam const* beams;
  Fragment const* fragments;
  Entry const* entries;
  Neighbour const* stencil;
  Row const* rows;
  Portion const* direct;
  Gradient* slopes;
  Jet* jets;
  Ticket* raw;
  System* systems;
  Column* correction;
  Column* applied;
  Chord const* chords;
  int const* starts;
  int const* incidents;
  Column* through;
  Ridge const* ridges;
  Lever const* lever;
  double* torque;
  Response const *angularMetrics, *axialMetrics;
  State const* old;
  State* next;
  State* bandState;
  Relax model;
  Stress const* postK;
  Stress* outK;
  TensorJet* faceK;
  TensorJet* gradientK;
  amrex::GpuArray<double, 2>* range;
  bool regularize = false;
  bool exteriorChord = false;
  Incident* incident = nullptr;
  DirectionMap directions[2]{};
  bool sharedArc = false;
  bool alignedCaps = false;
  RingBand const* rings = nullptr;
  Span const* phases = nullptr;
  AMREX_GPU_DEVICE Span const& faceSpan(int f) const {
    if (!rings)
      return span;
    int i = rings[patches[f].ring].phase;
    return i < 0 ? span : phases[i];
  }
  AMREX_GPU_DEVICE int peerFace(int f, int slot, int side) const {
    int base = rings ? rings[patches[f].ring].first : 0;
    return base + faceSpan(f).peer(f - base, slot, side);
  }

  // Even storage is indexed by source/q. Odd storage uses the opposite
  // slot at the neighbour. A link without a native neighbour keeps its
  // own slot. Thus the opposite post-collision output reuses the unique
  // incoming address, including at partial cells.
  AMREX_GPU_DEVICE amrex::Long slot(int id, int q, bool odd) const {
    constexpr auto opposite = d3q19::opposite;
    if (odd) {
      auto n = nodes[id];
      int const other = lookup[n.side * stride + grid.move(n.index, q)];
      if (other >= 0)
        return amrex::Long(opposite[q]) * count + other;
    }
    return amrex::Long(q) * count + id;
  }
  AMREX_GPU_DEVICE void beginAA(int i) const {
    auto n = nodes[i];
    auto p = poseAt[n.side].before;
    auto r = grid.centre(n.index);
    for (int q = 0; q < 19; ++q)
      outgoing[amrex::Long(q) * count + i] = population(old[i], r, p, q);
  }
  AMREX_GPU_DEVICE void finishAA(int i, double const* f, double inv, Pose p,
                                 Vec r, double tau,
                                 Stress const* projection = nullptr) const {
    auto const m = native(next[i], r, p), rest = native({}, r, p);
    YZ const point{r.y, r.z};
    constexpr auto cx = d3q19::cx, cy = d3q19::cy, cz = d3q19::cz;
    auto const force = p.force(m, point), f0 = p.force(rest, point);
#pragma unroll
    for (int q = 0; q < 19; ++q) {
      double const w = weight(q);
      double const cu = cy[q] * rest.uy + cz[q] * rest.uz;
      double const minus =
          EquilibriumFromProjection(w, cu, 1., 0., rest.uy, rest.uz) -
          GuoSourceFromProjection(cu, w, cx[q], cy[q], cz[q], rest, f0, 1.);
      double const v = PostCollisionPopulation<true>(
          minus + inv * f[q], w, cx[q], cy[q], cz[q], m, tau, force);
      double const base = PostCollisionPopulation<true>(minus, w, cx[q], cy[q],
                                                        cz[q], rest, tau, f0);
      if (!(minus + inv * f[q] > 0 && minus + inv * f[q] < 1 && v > 0 && v < 1))
        amrex::Gpu::Atomic::CAS(failure, 0, 8);
      // On a capped surface discard only the unresolved higher moments.
      // Reconstruct from the current collision before history blending.
      double const saved =
          projection ? post(m, point, p, q) + kinetic(*projection, m, q) : v;
      if (projection && !(saved > 0 && saved < 1))
        amrex::Gpu::Atomic::CAS(failure, 0, 8);
      outgoing[slot(i, q, !reversed)] = saved - base;
    }
  }
  AMREX_GPU_DEVICE double emit(int id, Vec r, Pose p, int q) const {
    if (outgoing)
      return outgoing[slot(id, q, reversed)];
    auto v = old[id];
    return population(v, r, p, q) +
           (postK ? kinetic(postK[id], native(v, r, p), q) : 0.);
  }
  AMREX_GPU_DEVICE double relax(int id, Vec pos, Pose p, Stress a, double inv,
                                Stress* unfiltered = nullptr) const {
    auto u = next[id];
    double tau;
    auto t = model.collide(a, inv, native(u, pos, p), native({}, pos, p),
                           {pos.y, pos.z}, p, &tau);
    // Sample every 256th site throughout the run; no grid-sized diagnostic
    // array.
    if ((id & 255) == 0) {
      amrex::Gpu::Atomic::Min(&(*range)[0], tau);
      amrex::Gpu::Atomic::Max(&(*range)[1], tau);
    }
    if (!(magnitude(t) < .5))
      amrex::Gpu::Atomic::CAS(failure, 0, 7);
    if (unfiltered)
      *unfiltered = t;
    int const slot = nodes[id].stress;
    if (slot >= 0) {
      // Mix the reconstruction tensor, including the partial direct
      // slope and short chords. Never mix the AA populations themselves.
      if (mix > 0) {
        Stress d = postK[slot];
        d.add(-1, t);
        t.add(mix, d);
      }
      outK[slot] = t;
    }
    return tau;
  }

  AMREX_GPU_DEVICE void differentiate(int i) const {
    Row r = rows[i];
    // Full AA updates the macros in place. After the face stage only
    // direct partial links still need the previous source macro.
    if (outgoing)
      bandState[i] = old[r.site];
    Gradient grad{};
    TensorJet h{};
    if (postK)
      h.value = postK[nodes[r.site].stress];
    for (int j = r.gradBegin; j < r.gradEnd; ++j) {
      auto const n = stencil[j];
      State const d = old[n.site] - old[r.site];
      if (postK) {
        Stress v = postK[nodes[n.site].stress];
        v.add(-1., h.value);
        h.dx.add(n.coefficient.x, v);
        h.dy.add(n.coefficient.y, v);
        h.dz.add(n.coefficient.z, v);
      }
      grad.x = grad.x + d * n.coefficient.x;
      grad.y = grad.y + d * n.coefficient.y;
      grad.z = grad.z + d * n.coefficient.z;
    }
    slopes[i] = grad;
    if (postK) {
      gradientK[i] = h;
    }
  }

  // Preserve the fitted derivative where a complete centred pair
  // is unavailable, including the transition from disk to cylinder.
  AMREX_GPU_DEVICE double diskSlopeChange(Site n, int q, double fit) const {
    constexpr auto opp = d3q19::opposite;
    int const lo = lookup[n.side * stride + grid.move(n.index, opp[q])];
    int const hi = lookup[n.side * stride + grid.move(n.index, q)];
    if (lo < 0 || hi < 0)
      return 0.;
    auto full = [&](int i) {
      int const b = nodes[i].band;
      return b == -1 || (b >= 0 && cuts[b].volume == 1.);
    };
    if (!full(lo) || !full(hi))
      return 0.;
    return .5 * (old[hi].x - old[lo].x) - fit;
  }

  template <bool saveVariation = false>
  AMREX_GPU_DEVICE void sample(int id) const {
    int const f = id / 2, s = id % 2;
    auto const a = patches[f];
    auto p = poseAt[s].before;
    State value{};
    Gradient g{};
    TensorJet avg{};
    bool const disk = alignedCaps && a.area.x != 0;
    YZ plane{};
    double total = 0;
    for (int j = a.first; j < a.end; ++j) {
      auto b = beams[j];
      for (int k = b.first; k < b.end; ++k) {
        auto const e = fragments[k];
        int const l = s ? e.inner : e.outer;
        Site const n = nodes[l];
        double const v = e.volume * weight(b.q);
        State u = old[l];
        if (postK) {
          auto d = delta(a.centre, cuts[n.band].position);
          avg.accumulate(gradientK[n.band], v, d.x, d.y, d.z);
        }
        if (trace || method == Scatter::S2) {
          auto const slope = slopes[n.band];
          if (disk && cuts[n.band].volume == 1.) {
            plane.y += v * diskSlopeChange(n, 3, slope.y.x);
            plane.z += v * diskSlopeChange(n, 5, slope.z.x);
          }
          u = u + slope.shift(delta(a.centre, cuts[n.band].position));
          g.x = g.x + slope.x * v;
          g.y = g.y + slope.y * v;
          g.z = g.z + slope.z * v;
        }
        value = value + u * v;
        total += v;
      }
    }
    double const iw = 1 / total;
    if (postK) {
      TensorJet t{};
      t.accumulate(avg, iw, 0, 0, 0);
      faceK[id] = t.rotate({p.c, p.s});
    }
    jets[id] = {value * iw, Gradient{g.x * iw, g.y * iw, g.z * iw}.world(p)};
    if (incident) {
      Incident incoming{};
      Column flux{};
      // Compare the actual incoming half space with its own affine
      // continuation.
      auto const& jet = jets[id];
      auto const local = faceK[id].rotate({p.c, -p.s});
      for (int j = a.first; j < a.end; ++j) {
        auto const b = beams[j];
        constexpr auto opp = d3q19::opposite;
        int const q = s ? b.q : opp[b.q];
        auto const centre = s ? b.centre : shift(b.centre, b.q);
        auto const v =
            jet.value +
            jet.derivative.shift(poseAt[s].world(delta(centre, a.centre)));
        double defect = 0.;
        for (int k = b.first; k < b.end; ++k) {
          auto const e = fragments[k];
          int const l = s ? e.inner : e.outer;
          auto const x = grid.centre(nodes[l].index);
          auto const d = delta(s ? e.point : shift(e.point, b.q), a.centre);
          auto const got = gather(flux, e, s, q, b.q);
          auto const eq = population(v, x, p, q) +
                          kinetic(local.at(d.x, d.y, d.z), native(v, x, p), q);
          defect += got - e.volume * eq;
          if constexpr (saveVariation) {
            // The full remap consumes both sides before collide reuses raw.
            // Leave the incident integral and its flux in native units.
            auto change =
                jet.derivative.shift(poseAt[s].world(delta(e.point, b.centre)));
            raw[k].amount[s] =
                got / e.volume - (eq + tangent(v, change, centre, p, q));
          }
        }
        incoming.set(q, defect / b.volume);
      }
      if (disk) {
        // Evaluate K_xt - d_t(j_x)/6 on the same source layer. The
        // opposite half ranges are half a cell from the disk, so the
        // mean still reproduces the face value of an affine stress.
        double const dx = (s ? -.5 : .5) * (a.area.x > 0 ? 1. : -1.);
        auto const d = p.rotate({plane.y * iw, plane.z * iw});
        auto const k = faceK[id].dx;
        incoming.setDiskStress({dx * k.xy - d.y / 6, dx * k.xz - d.z / 6});
      }
      incident[id] = incoming;
      // Retain the actual incoming flux in the existing constraint buffer.
      // The scatter kernel then reads each packet only for its outgoing part.
      systems[id].flux = flux;
    }
  }

  // All projections use inertial components. Scattering and the split
  // traction use the same overlap centroid. Edge and chord extrapolation
  // instead need the value at the receiver's panel centre.
  AMREX_GPU_DEVICE Vec peerOffset(int f, int s, int j, bool arc) const {
    int const g = peerFace(f, j, s);
    auto const x = poseAt[s].world(patches[f].centre);
    auto d = delta(x, poseAt[1 - s].world(patches[g].centre));
    if (arc) {
      auto const h = faceSpan(f).change[s][j];
      d.y += h.x * x.y - h.y * x.z;
      d.z += h.x * x.z + h.y * x.y;
    }
    return d;
  }
  AMREX_GPU_DEVICE TensorJet peerStress(int f, int s, bool arc) const {
    TensorJet t{};
    for (int j = 0; j < 3; ++j)
      if (faceSpan(f).part(j)) {
        int const g = peerFace(f, j, s);
        Vec const d = peerOffset(f, s, j, arc);
        t.accumulate(faceK[2 * g + 1 - s], faceSpan(f).part(j), d.x, d.y, d.z);
      }
    return t;
  }
  AMREX_GPU_DEVICE TensorJet donor(int f, int s) const {
    auto p = poseAt[s].before;
    return peerStress(f, s, sharedArc).rotate({p.c, -p.s});
  }
  AMREX_GPU_DEVICE double slopeK(int id, Vec d, Vec origin, Pose p,
                                 int q) const {
    if (!postK)
      return 0;
    auto const& h = gradientK[nodes[id].band];
    Stress t{};
    t.add(d.x, h.dx);
    t.add(d.y, h.dy);
    t.add(d.z, h.dz);
    return kinetic(
        t, native(outgoing ? bandState[nodes[id].band] : old[id], origin, p),
        q);
  }
  AMREX_GPU_DEVICE Jet neighbour(int f, int s) const {
    Jet result{};
    Vec const x = poseAt[s].world(patches[f].centre);
    for (int slot = 0; slot < 3; ++slot) {
      double w = faceSpan(f).part(slot);
      if (w == 0)
        continue;
      int const g = peerFace(f, slot, s);
      Jet const b = jets[2 * g + 1 - s];
      auto const& t = b.derivative;
      Vec const y = poseAt[1 - s].world(patches[g].centre);
      result.value = result.value + (b.value + t.shift(delta(x, y))) * w;
      result.derivative.x = result.derivative.x + t.x * w;
      result.derivative.y = result.derivative.y + t.y * w;
      result.derivative.z = result.derivative.z + t.z * w;
    }
    return result;
  }

  // The same amount leaves one patch and enters another. The stator
  // already streams this volume directly. Its dual in the rotor is a
  // virtual continuation across the chord with no intermediate collision.
  AMREX_GPU_DEVICE double coast(int s, Chord h, int index, Vec x, int q) const {
    auto const p = poseAt[s];
    Vec const origin = grid.centre(index);
    if (!s && !sharedArc) {
      int const l = lookup[index];
      auto const n = nodes[l];
      double f = emit(l, origin, p.before, q);
      if (n.band >= 0 && (trace || method == Scatter::S2))
        f += tangent(old[l],
                     slopes[n.band].shift(delta(x, cuts[n.band].position)),
                     origin, p.before, q);
      if (n.band >= 0)
        f += slopeK(l, delta(x, cuts[n.band].position), origin, p.before, q);
      return f;
    }
    // In the paired split the real stator flight A remains untouched.
    // Assign its residual A-C to the virtual chord on each overlap:
    // A-B-(A-C)=C-B. Only the two extrapolations C and B are needed here.
    bool const fromStator = s && exteriorChord;
    auto a = fromStator ? neighbour(h.entry, 1) : jets[2 * h.entry + s];
    auto b = fromStator ? neighbour(h.exit, 1) : jets[2 * h.exit + s];
    auto u = a.value +
             a.derivative.shift(p.world(delta(x, patches[h.entry].centre)));
    auto v =
        b.value + b.derivative.shift(p.world(delta(x, patches[h.exit].centre)));
    auto const mid = (u + v) * .5;
    double result = population(mid, origin, p.before, q);
    if (postK) {
      Stress t{};
      for (int i = 0; i < 2; ++i) {
        int const g = i ? h.exit : h.entry;
        auto const offset = delta(x, patches[g].centre);
        Vec d = fromStator ? offset : p.world(offset);
        auto const jet =
            fromStator
                ? peerStress(g, 1, false).rotate({p.before.c, -p.before.s})
                : faceK[2 * g + s];
        t.add(.5, jet.at(d.x, d.y, d.z));
      }
      result += kinetic(fromStator ? t : t.rotate({p.before.c, -p.before.s}),
                        native(mid, origin, p.before), q);
    }
    return result;
  }
  AMREX_GPU_DEVICE void pass(int id) const {
    constexpr auto opp = d3q19::opposite;
    int const s = id % 2;
    auto h = chords[id / 2];
    int const q = h.q, r = opp[q];
    double const v = (s ? 1 : -1) * h.volume;
    Column net{};
    auto const p = poseAt[s].after;
    net.add(v * coast(s, h, h.sourceIndex, h.point, q),
            column(p, grid.centre(h.targetIndex), q));
    net.add(-v * coast(s, h, h.targetIndex, shift(h.point, q), r),
            column(p, grid.centre(h.sourceIndex), r));
    through[id] = net;
  }
  AMREX_GPU_DEVICE TensorJet leverJet(int i) const {
    TensorJet t = faceK[i];
    if (!incident)
      return t;
    // The even pair carries K + jj/rho. Its midpoint value is already
    // in ridge(). Add only the gradient for the discrete lever arm.
    auto const j = jets[i];
    State const u = j.value * (1. / (1. + j.value.r));
    auto derivative = [=](State d) {
      return Stress{u.x * (2 * d.x - u.x * d.r),
                    u.y * (2 * d.y - u.y * d.r),
                    u.z * (2 * d.z - u.z * d.r),
                    u.x * d.y + u.y * d.x - u.x * u.y * d.r,
                    u.x * d.z + u.z * d.x - u.x * u.z * d.r,
                    u.y * d.z + u.z * d.y - u.y * u.z * d.r};
    };
    t.dx.add(1., derivative(j.derivative.x));
    t.dy.add(1., derivative(j.derivative.y));
    t.dz.add(1., derivative(j.derivative.z));
    return t;
  }
  AMREX_GPU_DEVICE void ridge(int id) const {
    constexpr auto cx = d3q19::cx, cy = d3q19::cy, cz = d3q19::cz,
                   op = d3q19::opposite;
    auto const h = ridges[id / 2];
    int const s = id % 2;
    Frame const frame = poseAt[s];
    // Share the physical trace at each edge. The discrete lever term
    // below uses the gradient belonging to its own lattice.
    auto traceAt = [&](int f, TensorJet& k) {
      Jet j = jets[2 * f + s];
      if (postK)
        k = faceK[2 * f + s];
      if (sharedArc) {
        auto const b = neighbour(f, s);
        j.value = (j.value + b.value) * .5;
        j.derivative.x = (j.derivative.x + b.derivative.x) * .5;
        j.derivative.y = (j.derivative.y + b.derivative.y) * .5;
        j.derivative.z = (j.derivative.z + b.derivative.z) * .5;
        TensorJet avg{};
        avg.accumulate(k, .5, 0., 0., 0.);
        avg.accumulate(peerStress(f, s, false), .5, 0., 0., 0.);
        k = avg;
      }
      return j;
    };
    TensorJet ka{}, kb{};
    auto const a = traceAt(h.a, ka), b = traceAt(h.b, kb);
    auto const m = h.middle;
    auto u = (a.value + b.value +
              a.derivative.shift(frame.world(delta(m, patches[h.a].centre))) +
              b.derivative.shift(frame.world(delta(m, patches[h.b].centre)))) *
             .5;
    Stress t{};
    if (postK) {
      for (int j = 0; j < 2; ++j) {
        int const f = j ? h.b : h.a;
        auto const d = frame.world(delta(m, patches[f].centre));
        t.add(.5, (j ? kb : ka).at(d.x, d.y, d.z));
      }
      t = t.rotate({frame.before.c, -frame.before.s});
    }
    double sum = 0;
    for (int q = 1; q < 19; ++q) {
      if (q > op[q] || (cy[q] && cz[q]))
        continue;
      Vec const e = frame.world({double(cx[q]), double(cy[q]), double(cz[q])});
      State const d = (a.derivative.shift(e) + b.derivative.shift(e)) * .5;
      double const hq = e.x * u.x + e.y * u.y + e.z * u.z;
      double const even =
          2 * t.population(q) +
          weight(q) * (2 * u.r +
                       (9 * hq * hq - 3 * (u.x * u.x + u.y * u.y + u.z * u.z)) /
                           (1 + u.r) -
                       3 * (e.x * d.x + e.y * d.y + e.z * d.z));
      sum += ridgeWeight(h, q) * even;
    }
    if (postK)
      sum += .5 * (lever[id / 2].apply(leverJet(2 * h.a + s), frame.before) +
                   lever[id / 2].apply(leverJet(2 * h.b + s), frame.before));
    torque[id] = s ? sum : -sum;
  }
  AMREX_GPU_DEVICE void edge(Column& flux, int f, int g, Response const& m,
                             double sign) const {
    Pose const p = poseAt[1].before;
    auto u = (jets[2 * f + 1].value + jets[2 * g + 1].value) * .5;
    auto j = p.inverse({u.y, u.z});
    double const ir = 1 / (1 + u.r);
    auto const v = m.evaluate(u.r, {u.x * ir, j.y * ir, j.z * ir});
    auto const k = p.rotate({v.y, v.z});
    flux.add(sign, Column{{v.m, v.x, k.y, k.z, v.l}});
  }
  AMREX_GPU_DEVICE double gather(Column& flux, Fragment e, int side, int q,
                                 int outward) const {
    int const l = side ? e.inner : e.outer;
    Site const n = nodes[l];
    Vec const pos = grid.centre(n.index);
    auto const frame = poseAt[side];
    double fi = emit(l, pos, frame.before, q);
    if (trace || method == Scatter::S2) {
      Vec const x = side ? e.point : shift(e.point, outward);
      fi += slopeK(l, delta(x, cuts[n.band].position), pos, frame.before, q);
      fi +=
          tangent(old[l], slopes[n.band].shift(delta(x, cuts[n.band].position)),
                  pos, frame.before, q);
    }
    double const amount = e.volume * fi;
    flux.add(amount, column(frame.after, shift(pos, q), q));
    return amount;
  }
  AMREX_GPU_DEVICE void collide(int id) const {
    constexpr auto opp = d3q19::opposite;
    int const f = id / 2, s = id % 2;
    auto const a = patches[f];
    auto const frame = poseAt[s];
    auto const p = frame.before;
    Jet const other = neighbour(f, s);
    auto const stress = postK ? donor(f, s) : TensorJet{};
    State const avg = (jets[id].value + other.value) * .5;
    System sys{};
    if (incident)
      sys.flux = systems[id].flux;
    for (int j = a.first; j < a.end; ++j) {
      auto b = beams[j];
      int const q = s ? b.q : opp[b.q], r = opp[q];
      double const w = weight(q);
      Vec const target = s ? b.centre : shift(b.centre, b.q);
      Vec const upstream = shift(target, q);
      State const traceValue =
          other.value +
          other.derivative.shift(frame.world(delta(upstream, a.centre)));
      // Only the raw collision and S1 need a beam-wide mean before
      // scattering. For the opposite affine trace the incident and
      // emitted amounts can be read and assembled in a single pass.
      double residual = 0.;
      if (incident)
        for (int i = 0; i < 3; ++i)
          if (faceSpan(f).part(i)) {
            auto const& src = incident[2 * peerFace(f, i, s) + 1 - s];
            residual += faceSpan(f).part(i) * directions[s].read(src, r);
          }
      double dotMean = 0, emitted = 0;
      if (!trace || method == Scatter::S1) {
        double incoming = 0;
        for (int k = b.first; k < b.end; ++k) {
          auto const e = fragments[k];
          int const l = s ? e.inner : e.outer;
          Site const n = nodes[l];
          if (method == Scatter::S1)
            dotMean +=
                e.volume * project(native(old[l], cuts[n.band].position, p), r);
          if (!trace)
            incoming += gather(sys.flux, e, s, q, b.q);
        }
        dotMean /= b.volume;
        if (!trace) {
          double const even = b.volume * (population(avg, a.centre, p, q) +
                                          population(avg, a.centre, p, r));
          emitted = initialOutgoing(incoming, 0., even).toA;
        }
      }
      for (int k = b.first; k < b.end; ++k) {
        auto const e = fragments[k];
        int const l = s ? e.inner : e.outer;
        Site const n = nodes[l];
        auto pos = grid.centre(n.index);
        if (trace && !incident)
          gather(sys.flux, e, s, q, b.q);
        auto const out = column(frame.after, pos, r);
        double affine = 0, du = 0;
        if (method == Scatter::S2) {
          affine = tangent(
              traceValue,
              other.derivative.shift(frame.world(delta(e.point, b.centre))),
              upstream, p, r);
        } else if (method == Scatter::S1) {
          du = project(native(old[l], cuts[n.band].position, p), r) - dotMean;
        }
        auto const src = shift(pos, q);
        Vec const at = delta(shift(e.point, s ? b.q : 0), a.centre);
        double const packet =
            trace ? b.volume * (residual + population(traceValue, src, p, r) +
                                (postK ? kinetic(stress.at(at.x, at.y, at.z),
                                                 native(traceValue, src, p), r)
                                       : 0.))
                  : emitted;
        double const value =
            scatter(method, e.volume / b.volume, packet, e.volume, 1 + avg.r, w,
                    dotMean, du, affine);
        raw[k].amount[s] = value;
        sys.flux.add(-value, out);
        sys.accumulate(out, e.volume * w);
      }
    }
    for (int i = starts[f]; i < starts[f + 1]; ++i) {
      int const t = incidents[i];
      sys.flux.add(t > 0 ? 1 : -1, through[2 * (std::abs(t) - 1) + s]);
    }
    for (int h : a.edge)
      if (h)
        sys.flux.a[4] -= (h > 0 ? 1. : -1.) * torque[2 * (std::abs(h) - 1) + s];
    if (s) {
      int const l = adjacent(id, -1) / 2, r = adjacent(id, 1) / 2;
      edge(sys.flux, f, r, angularMetrics[f], -1.);
      edge(sys.flux, f, l, angularMetrics[l], 1.);
      // There is one flux per shared chord, read by both neighbours.
      for (int sign = -1; sign <= 1; sign += 2) {
        int g = sign < 0 ? a.next : a.previous;
        int otherRing = patches[g].ring;
        if (otherRing == a.ring)
          continue;
        int n =
            rings ? amrex::max(1, rings[otherRing].count / rings[a.ring].count)
                  : 1;
        int metric = sign < 0 ? a.ring : otherRing;
        for (int j = 0; j < n; ++j)
          edge(sys.flux, f, g + j, axialMetrics[metric], double(sign));
      }
    }
    systems[id] = sys;
  }
  AMREX_GPU_DEVICE static double project(lbm3d::Moments m, int q) {
    constexpr auto x = d3q19::cx, y = d3q19::cy, z = d3q19::cz;
    return x[q] * m.ux + y[q] * m.uy + z[q] * m.uz;
  }

  // Low-Mach odd part of the incoming half-step trace at tau=1.
  // Its contribution to momentum flux follows from the fourth-order
  // isotropy tensor of the full stencil.
  AMREX_GPU_DEVICE static Vec viscous(Gradient g, Vec n) {
    double const tr = g.x.x + g.y.y + g.z.z;
    auto a = g.shift(n);
    return {-(a.x + n.x * (g.x.x + tr) + n.y * g.x.y + n.z * g.x.z) / 6,
            -(a.y + n.x * g.y.x + n.y * (g.y.y + tr) + n.z * g.y.z) / 6,
            -(a.z + n.x * g.z.x + n.y * g.z.y + n.z * (g.z.z + tr)) / 6};
  }
  AMREX_GPU_DEVICE void splitFlux(System& sys, int id, int slot) const {
    int const f = id / 2, s = id % 2;
    Frame const frame = poseAt[s];
    auto const patch = patches[f];
    auto const r = frame.world(patch.centre);
    auto const n = frame.world(patch.area);
    auto const u = jets[id].value;
    auto const h = faceSpan(f).change[s][slot];
    double const sign = s ? 1. : -1.;
    double const dnY = sign * (h.x * n.y - h.y * n.z),
                 dnZ = sign * (h.x * n.z + h.y * n.y);
    double const m = dnY * u.y + dnZ * u.z;
    double const ir = 1 / (1 + u.r);
    double const py = ir * m * u.y + dnY * u.r / 3;
    double const pz = ir * m * u.z + dnZ * u.r / 3;
    double const a = r.y * u.z - r.z * u.y, b = -r.y * u.y - r.z * u.z;
    double const c = n.y * u.y + n.z * u.z, d = n.y * u.z - n.z * u.y;
    double const torque =
        ir * ((sign * (h.x * a + h.y * b)) * u.x * n.x +
              .5 * (sign * (h.xx * (a * c - b * d) + h.xy * (a * d + b * c))));
    sys.flux.add(1., Column{{m, ir * m * u.x, py, pz, torque}});
    // Split the affine part about the same centroid. All variable
    // terms below are linear in zero-mean angular moments.
    auto const g = jets[id].derivative;
    Vec const dr{0, h.x * r.y - h.y * r.z, h.x * r.z + h.y * r.y};
    auto const v = g.shift(dr);
    // For the angular change of normal and lever, the two half ranges
    // each supply half of the even stress. Retain the local mass flux.
    auto rate = g;
    if (sharedArc) {
      auto const rhs = neighbour(f, s).derivative;
      rate = {(g.x + rhs.x) * .5, (g.y + rhs.y) * .5, (g.z + rhs.z) * .5};
    }
    auto t = viscous(rate, n), dt = viscous(rate, {0, dnY, dnZ});
    if (postK) {
      auto const& jet = faceK[id];
      Stress opposite{}, a = jet.value;
      if (sharedArc) {
        opposite = peerStress(f, s, true).value;
        a = {};
        a.add(.5, jet.value);
        a.add(.5, opposite);
      }
      // Half-step mass flux from the first moment of K(x - t c).
      sys.flux.a[0] -= .5 * (dnY * (jet.dx.xy + jet.dy.yy + jet.dz.yz) +
                             dnZ * (jet.dx.xz + jet.dy.yz + jet.dz.zz));
      auto projectK = [](Stress a, Vec b) {
        return Vec{a.xx * b.x + a.xy * b.y + a.xz * b.z,
                   a.xy * b.x + a.yy * b.y + a.yz * b.z,
                   a.xz * b.x + a.yz * b.y + a.zz * b.z};
      };
      auto add = [](Vec& b, Vec v) {
        b.x += v.x;
        b.y += v.y;
        b.z += v.z;
      };
      // The gradient and post-collision stress act through the same lever.
      double const X = r.y * n.y - r.z * n.z, Y = r.y * n.z + r.z * n.y;
      double const yz = a.yz - (incident ? (rate.y.z + rate.z.y) / 6 : 0.);
      double const diff =
          .5 * (a.zz - a.yy) - (incident ? (rate.z.z - rate.y.y) / 6 : 0.);
      double const A = yz * X + diff * Y;
      double const B = -yz * Y + diff * X;
      sys.flux.a[4] += sign * ((h.xx - 2 * h.x) * A + (h.xy - 2 * h.y) * B);
      add(t, projectK(a, n));
      if (alignedCaps && n.x != 0.) {
        // This correction applies only to the changing lever arm.
        auto d = incident[id].diskStress();
        for (int i = 0; i < 3; ++i) {
          double const w = faceSpan(f).part(i);
          if (!w)
            continue;
          auto const other =
              incident[2 * peerFace(f, i, s) + 1 - s].diskStress();
          d.y += w * other.y;
          d.z += w * other.z;
        }
        t.y += .5 * n.x * d.y;
        t.z += .5 * n.x * d.z;
      }
      add(dt, projectK(a, {0, dnY, dnZ}));
      // Average the two zero-mean increments. Subtract the peer's
      // overlap-weighted mean so summing the arcs recovers this panel.
      Stress dk{};
      double const weight = sharedArc ? .5 * sign : sign;
      dk.add(weight * dr.y, jet.dy);
      dk.add(weight * dr.z, jet.dz);
      if (sharedArc) {
        auto const d = peerOffset(f, s, slot, true);
        int const other = 2 * peerFace(f, slot, s) + 1 - s;
        dk.add(weight, faceK[other].at(d.x, d.y, d.z));
        dk.add(-weight, opposite);
      }
      add(dt, projectK(dk, n));
    }
    double const dm = sign * (v.x * n.x + v.y * n.y + v.z * n.z);
    double const un = sign * ir * (u.x * n.x + c);
    double const j = ir * (dm - v.r * un), pressure = sign * v.r / 3;
    double const x = j * u.x + un * v.x + pressure * n.x + dt.x;
    double const y = j * u.y + un * v.y + pressure * n.y + dt.y;
    double const z = j * u.z + un * v.z + pressure * n.z + dt.z;
    sys.flux.add(
        1., Column{{dm, x, y, z,
                    r.y * z - r.z * y + sign * (dr.y * t.z - dr.z * t.y)}});
  }
  AMREX_GPU_DEVICE int adjacent(int id, int offset) const {
    int const f = id / 2, width = 2 * faceSpan(f).sectors;
    int const local =
        rings ? id - 2 * rings[patches[f].ring].first : id % width;
    return id - local + (local + width + 2 * offset) % width;
  }
  // One solve per overlapping pair. Both sides read the very same
  // coefficients. No averaging of the constraints across adjacent panels.
  AMREX_GPU_DEVICE void balance(int f, double* audit) const {
    for (int slot = 0; slot < 3; ++slot) {
      if (!faceSpan(f).part(slot))
        continue;
      int const i = 2 * f + 1, j = 2 * peerFace(f, slot, 1);
      auto a = systems[i], b = systems[j];
      splitFlux(a, i, slot);
      splitFlux(b, j, slot);
      auto const coeff = joint(a, b, failure);
      correction[3 * f + slot] = coeff;
      amrex::Gpu::Atomic::Max(audit, defect(a, b, coeff));
    }
  }

  AMREX_GPU_DEVICE void checkPair(int f, double* audit) const {
    for (int slot = 0; slot < 3; ++slot) {
      if (!faceSpan(f).part(slot))
        continue;
      int const i = 2 * f + 1, j = 2 * peerFace(f, slot, 1);
      Column net = applied[3 * i + slot];
      net.add(1, applied[3 * j + slot]);
      double const size = systems[i].gram[0][0] + systems[j].gram[0][0];
      for (double v : net.a) {
        if (!(std::abs(v) < 1.e-12 * size))
          amrex::Gpu::Atomic::CAS(failure, 0, 2);
        amrex::Gpu::Atomic::Max(audit, std::abs(v) / size);
      }
    }
  }

  // At the periodic box only yz diagonals can change the moment
  // about x. Count both displacements when a link wraps at a corner.
  AMREX_GPU_DEVICE void periodic(int t, double* sum) const {
    constexpr auto cy = d3q19::cy, cz = d3q19::cz;
    int const i = t % grid.nx - grid.nx / 2;
    int const line = t / grid.nx;
    int const n = line < (2 * grid.nz) ? line : line - 2 * grid.nz;
    bool const yface = line < 2 * grid.nz;
    int const j =
        yface ? (n % 2 ? grid.ny / 2 - 1 : -grid.ny / 2) : n / 2 - grid.ny / 2;
    int const k =
        yface ? n / 2 - grid.nz / 2 : (n % 2 ? grid.nz / 2 - 1 : -grid.nz / 2);
    int const idx = grid.cell(i, j, k);

    auto const x = grid.centre(idx);
    double flux = 0;
    for (int q = 1; q < 19; ++q) {
      if (!cy[q] || !cz[q] || (yface ? cy[q] : cz[q]) != (n % 2 ? 1 : -1))
        continue;
      int const dl = cy[q] * cz[q] * (yface ? -grid.ny : grid.nz);
      flux += dl * emit(lookup[idx], x, poseAt[0].before, q);
    }
    amrex::Gpu::Atomic::Add(sum, flux);
  }

  // Accumulate the actual emitted amounts separately on each piece of
  // the overlap. Subtract before summing to avoid cancellation. The sum
  // across slots is the only value streamed into the target cell.
  AMREX_GPU_DEVICE void realize(int id, double* worst) const {
    constexpr auto opp = d3q19::opposite;
    int const s = id % 2, f = id / 2;
    auto const patch = patches[f];
    auto const p = poseAt[s];
    Column coeff[3]{}, change[3]{}, actual{};
    for (int t = 0; t < 3; ++t)
      if (faceSpan(f).part(t)) {
        int const rotor = s ? f : peerFace(f, t, 0);
        coeff[t] = correction[3 * rotor + t];
      }
    for (int j = patch.first; j < patch.end; ++j) {
      auto const b = beams[j];
      int const r = s ? opp[b.q] : b.q;
      for (int k = b.first; k < b.end; ++k) {
        auto const h = fragments[k];
        auto const pos = grid.centre(nodes[s ? h.inner : h.outer].index);
        auto const c = column(p.after, pos, r);
        double const before = raw[k].amount[s];
        auto const src = shift(pos, opp[r]);
        double const reference = h.volume * post(native({}, src, p.before),
                                                 {src.y, src.z}, p.before, r);
        double after = 0;
        for (int t = 0; t < 3; ++t) {
          double const w = faceSpan(f).part(t);
          if (!w)
            continue;
          double const value = before + h.volume * weight(r) * coeff[t].dot5(c);
          if (!(value + reference > 0) &&
              amrex::Gpu::Atomic::CAS(failure, 0, 3) == 0) {
            printf("PG_INFEASIBLE %d patch %d side %d slot %d part %.9g dir %d "
                   "at %.3g %.3g %.3g vol %.9g base %.9g before %.9g after "
                   "%.9g lambda %.9g %.9g %.9g %.9g %.9g\n",
                   tick, f, s, t, w, r, pos.x, pos.y, pos.z, h.volume,
                   reference / h.volume, before / h.volume, value / h.volume,
                   coeff[t].a[0], coeff[t].a[1], coeff[t].a[2], coeff[t].a[3],
                   coeff[t].a[4]);
          }
          change[t].add(value - before, c);
          after += w * value;
        }
        raw[k].amount[s] = after;
        actual.add(after - before, c);
      }
    }
    for (int t = 0; t < 3; ++t)
      if (faceSpan(f).part(t)) {
        auto a = systems[id];
        splitFlux(a, id, t);
        a.flux.add(-1, change[t]);
        applied[3 * id + t] = a.flux;
        actual.add(-faceSpan(f).part(t), change[t]);
      }
    for (double v : actual.a)
      amrex::Gpu::Atomic::Max(worst, std::abs(v) / systems[id].gram[0][0]);
  }
  // Outside the incidence band a full destination has nineteen full
  // direct links. Keep it out of the variable-length fragment loop.
  template <bool AA = false> AMREX_GPU_DEVICE void full(int id) const {
    constexpr auto dx = d3q19::cx, dy = d3q19::cy, dz = d3q19::cz;
    auto const n = nodes[id];
    if (n.band != -1)
      return;
    auto const p = poseAt[n.side];
    int const x = n.index % grid.nx, y = (n.index / grid.nx) % grid.ny,
              z = n.index / (grid.nx * grid.ny);
    int const plane = grid.nx * grid.ny;
    auto const pos = grid.centre(n.index);
    State u{};
    Stress a2{};
    constexpr auto opposite = d3q19::opposite;
    double f[19];
    // Constant velocities reduce symmetric tensor contractions to sparse sums.
#pragma unroll
    for (int q = 0; q < 19; ++q) {
      int const i = x - dx[q], j = y - dy[q], k = z - dz[q];
      int const src = (i < 0          ? grid.nx - 1
                       : i == grid.nx ? 0
                                      : i) +
                      grid.nx * (j < 0          ? grid.ny - 1
                                 : j == grid.ny ? 0
                                                : j) +
                      plane * (k < 0          ? grid.nz - 1
                               : k == grid.nz ? 0
                                              : k);
      int const l = lookup[n.side * stride + src];
      if (l < 0) {
        amrex::Gpu::Atomic::CAS(failure, 0, 4);
        return;
      }
      if constexpr (AA) {
        double v = outgoing[reversed ? amrex::Long(opposite[q]) * count + id
                                     : amrex::Long(q) * count + l];
        f[q] = v;
        receive(a2, q, v);
        auto m = column(p.after, pos, q);
        u = u + State{v, v * m.a[1], v * m.a[2], v * m.a[3]};
      } else if (!n.side) {
        auto const b = old[l];
        double const rho = 1 + b.r;
        double const vx = b.x / rho, vy = b.y / rho, vz = b.z / rho;
        double const v =
            EquilibriumFromProjection(weight(q),
                                      dx[q] * vx + dy[q] * vy + dz[q] * vz, rho,
                                      vx, vy, vz) -
            weight(q) + (postK ? kinetic(postK[l], {rho, vx, vy, vz}, q) : 0.);
        if (postK)
          receive(a2, q, v);
        u = u + State{v, dx[q] * v, dy[q] * v, dz[q] * v};
      } else {
        Vec const a{pos.x - dx[q], pos.y - dy[q], pos.z - dz[q]};
        double const v = emit(l, a, p.before, q);
        if (postK)
          receive(a2, q, v);
        auto const m = column(p.after, pos, q);
        u = u + State{v, v * m.a[1], v * m.a[2], v * m.a[3]};
      }
    }
    next[id] = u;
    if constexpr (AA) {
      double tau = model.active() ? relax(id, pos, p.after, a2, 1.) : 1.;
      finishAA(id, f, 1., p.after, pos, tau);
    } else if (postK)
      relax(id, pos, p.after, a2, 1);
    if (!(u.r > -.5 && u.norm() < .5))
      amrex::Gpu::Atomic::CAS(failure, 0, 5);
  }
  template <bool AA = false, bool externalStator = false>
  AMREX_GPU_DEVICE void stream(int id) const {
    double f[19]{};
    constexpr auto opp = d3q19::opposite;
    Site const n = nodes[id];
    int const side = n.side;
    auto const p = poseAt[side];
    Vec const pos = grid.centre(n.index);
    State u{};
    Stress a2{};
#pragma unroll
    for (int q = 0; q < 19; ++q) {
      int const idx = grid.move(n.index, opp[q]);
      int const l = lookup[side * stride + idx];
      if (l < 0)
        continue;
      auto const origin = grid.centre(idx);
      double v = emit(l, origin, p.before, q);
      int const band = nodes[l].band;
      if (band >= 0) {
        auto const d = direct[band * 19 + q];
        v *= d.volume;
        v += slopeK(l, d.offset, origin, p.before, q);
        if (trace || method == Scatter::S2)
          v += tangent(AA ? bandState[band] : old[l],
                       slopes[band].shift(d.offset), origin, p.before, q);
      }
      if constexpr (AA)
        f[q] = v;
      if (postK)
        receive(a2, q, v);
      auto const m = column(p.after, shift(origin, q), q);
      u = u + State{v, v * m.a[1], v * m.a[2], v * m.a[3]};
    }
    {
      Row const row = rows[n.band];
      for (int j = row.begin; j < row.end; ++j) {
        auto const e = entries[j];
        int const q = beams[e.beam].q;
        int const r = side ? opp[q] : q;
        auto const m = column(p.after, pos, r);
        double const value = raw[e.piece].amount[side];
        if constexpr (AA)
          f[r] += value;
        if (postK)
          receive(a2, r, value);
        u = u + State{value, value * m.a[1], value * m.a[2], value * m.a[3]};
      }
    }
    next[id] = u * (1 / cuts[n.band].volume);
    if constexpr (AA) {
      double inv = 1 / cuts[n.band].volume;
      Stress k{};
      double tau = postK ? relax(id, pos, p.after, a2, inv, &k) : 1.;
      // The equivalent input on a capped stator is unique only on the
      // low-relaxation branch. Reject a branch change before exporting.
      if (externalStator && !side && regularize &&
          !(tau < .5 * (1. + model.tau)))
        amrex::Gpu::Atomic::CAS(failure, 0, 12);
      // The solver owns the next stator collision. Export arrivals, not
      // already collided packets. The force-free equilibrium shift in
      // filter<false> preserves the non-equilibrium part in either convention.
      if (externalStator && !side && !regularize) {
        for (int q = 0; q < 19; ++q) {
          double v = inv * f[q];
          if (!(v + weight(q) > 0 && v + weight(q) < 1))
            amrex::Gpu::Atomic::CAS(failure, 0, 8);
          outgoing[slot(id, q, !reversed)] = v;
        }
      } else
        finishAA(id, f, inv, p.after, pos, tau, regularize ? &k : nullptr);
    } else if (postK)
      relax(id, pos, p.after, a2, 1 / cuts[n.band].volume);
    if (!(next[id].r > -.5 && next[id].norm() < .5))
      amrex::Gpu::Atomic::CAS(failure, 0, 6);
  }
};

template <class T> using Device = amrex::Gpu::DeviceVector<T>;
template <class T> Device<T> workspace(std::size_t size) {
  Device<T> d;
  d.resize(size, amrex::GrowthStrategy::Exact);
  // Exact suppresses growth reserve. Arena alignment can still return a
  // larger FatPtr, so report the actual capacity separately.
  AMREX_ALWAYS_ASSERT(d.size() == size && d.capacity() >= size);
  return d;
}
template <class T> Device<T> upload(Host<T> const& v) {
  auto d = workspace<T>(v.size());
  amrex::Gpu::copy(amrex::Gpu::hostToDevice, v.begin(), v.end(), d.begin());
  return d;
}

// Normalized defect is checked on each overlap before it is added to a
// panel. The end-to-end conservation audit separately reads the evolved state.
AMREX_GPU_DEVICE inline double defect(System const& a, System const& b,
                                      Column c) {
  double worst = 0;
  for (int i = 0; i < 5; ++i) {
    double r = a.flux.a[i] + b.flux.a[i];
    for (int j = 0; j < 5; ++j) {
      int k = amrex::max(i, j), l = amrex::min(i, j);
      r -= (a.gram[k][l] + b.gram[k][l]) * c.a[j];
    }
    worst = amrex::max(worst, std::abs(r));
  }
  return worst / (a.gram[0][0] + b.gram[0][0]);
}

// Make a row of the orthogonal residual in sqrt(volume) coordinates.
// Retain each cell's grid-centre lever in addition to the fluid centroid.
// The former protects angular momentum, the latter affine momentum densities.
struct Tap {
  int band = -1;
  // Only the centre tap holds the axial distance to the nearest end disk.
  // This occupies the padding before weight. Straight generators need no
  // curved-end approximation.
  float distance = 0;
  double weight = 0;
  AMREX_GPU_HOST_DEVICE double scale(int pass) const {
    if (pass < 2)
      return 1.;
    return distance >= 4 ? 0. : distance <= 2 ? 1. : .5 * (4. - distance);
  }
};
inline Host<Tap> highpass(Layout const& l) {
  Host<Tap> taps(19 * l.rows.size());
  for (int i = 0; i < int(l.rows.size()); ++i) {
    auto const a = l.nodes[l.rows[i].site];
    if (l.capped) {
      double const x = l.grid.centre(a.index).x;
      double d = std::numeric_limits<double>::max();
      for (double end : {-l.profile.radius, l.profile.radius}) {
        if (l.profile.line(end) > 0)
          d = std::min(d, std::abs(x - end));
      }
      taps[19 * i].distance = float(d);
    }
    double v[6][19]{}, w[19]{};
    for (int q = 0; q < 19; ++q) {
      int const j = l.find(l.grid.move(a.index, q), a.side);
      if (j < 0 || l.nodes[j].band < 0)
        continue;
      auto const b = l.nodes[j];
      auto d = delta(b.position, a.position);
      auto e = displacement(q);
      if (d.x > .5 * l.grid.nx)
        d.x -= l.grid.nx;
      if (d.x < -.5 * l.grid.nx)
        d.x += l.grid.nx;
      taps[i * 19 + q].band = b.band;
      w[q] = std::sqrt(b.volume);
      v[0][q] = w[q];
      v[1][q] = w[q] * e.y;
      v[2][q] = w[q] * e.z;
      v[3][q] = w[q] * d.x;
      v[4][q] = w[q] * d.y;
      v[5][q] = w[q] * d.z;
    }
    for (int k = 0; k < 6; ++k) {
      for (int pass = 0; pass < 2; ++pass)
        for (int j = 0; j < k; ++j) {
          double dot = 0;
          for (int q = 0; q < 19; ++q)
            dot += v[k][q] * v[j][q];
          for (int q = 0; q < 19; ++q)
            v[k][q] -= dot * v[j][q];
        }
      double norm = 0;
      for (double x : v[k])
        norm += x * x;
      double inv = norm > 1.e-20 ? 1 / std::sqrt(norm) : 0;
      for (double& x : v[k])
        x *= inv;
    }
    for (int q = 0; q < 19; ++q) {
      auto& t = taps[i * 19 + q];
      if (t.band < 0)
        continue;
      double r = q == 0 ? 1. : 0.;
      for (auto& a : v)
        r -= a[0] * a[q];
      t.weight = w[0] * w[q] * r;
    }
  }
  return taps;
}
// Only surface moments and pair coefficients cross the domain boundary.
// Callbacks complete on the current AMReX stream before their consumer.
struct SurfacePeer {
  virtual ~SurfacePeer() = default;
  virtual void predictions(Exchange const&) = 0;
  virtual void constraints(Exchange const&) = 0;
  virtual void multipliers(Exchange const&) = 0;
  virtual void readback(Exchange const&) = 0;
};
struct Flow {
  int owner;
  SurfacePeer* peer;
  double beta = 0;
  bool capped = false;
  Device<Tap> taps;
  Device<State> high;
  Device<Incident> incident;
  bool exteriorChord = false;
  bool incidentCylinder = false;
  bool alignedCaps = false;
  void enableAA(Layout const& plan, bool incoming = false) {
    AMREX_ALWAYS_ASSERT(aa.empty());
    aa = workspace<double>(19 * plan.nodes.size());
    if (!model.active() || plan.rows.empty())
      return;
    // Select the geometry once, when the AA transport is known.
    // Other shapes retain the original graph construction.
    incidentCylinder = incoming && plan.profile.shape == 2;
    alignedCaps = incidentCylinder &&
                  plan.profile.radius == std::floor(plan.profile.radius);
    lever = upload(leverEdges(plan, incidentCylinder));
    exteriorChord = plan.capped;
    if (incoming) {
      incident = workspace<Incident>(jets.size());
      return;
    }
    mix = .03;
    capped = plan.capped;
    beta = capped ? .1 : 1. / 40;
    taps = upload(highpass(plan));
    high = workspace<State>(plan.rows.size());
  }
  double mix = 0;
  Device<double> aa;
  Grid grid;
  int sectors;
  Device<RingBand> rings;
  Host<int> phaseCounts;
  Device<Span> phases;
  int stressCount = 0;
  Device<Site> nodes;
  Device<Cut> cuts;
  static Device<Site> sites(Layout const& plan, bool compact, int& count) {
    Host<Site> result;
    result.reserve(plan.nodes.size());
    for (auto const& n : plan.nodes)
      result.push_back({n.index, n.side, n.band, compact ? -1 : count++});
    if (compact) {
      auto include = [&](int i) {
        if (result[i].stress < 0)
          result[i].stress = count++;
      };
      for (auto r : plan.rows)
        include(r.site);
      for (auto t : plan.stencil)
        include(t.site);
    }
    return upload(result);
  }
  static Device<Cut> geometry(Layout const& plan) {
    Host<Cut> result;
    result.reserve(plan.rows.size());
    for (auto const& row : plan.rows) {
      auto const& n = plan.nodes[row.site];
      AMREX_ALWAYS_ASSERT(n.band == int(result.size()));
      result.push_back({n.position, n.volume});
    }
    return upload(result);
  }
  Device<int> lookup;
  Device<Row> rows;
  Device<Neighbour> stencil;
  Device<Entry> entries;
  Device<Fragment> fragments;
  Device<Beam> beams;
  Device<Patch> patches;
  Device<Portion> direct;
  Device<Gradient> gradients;
  Device<Jet> jets;
  Device<Ticket> raw;
  Device<System> systems;
  Device<Column> correction, applied;
  // In release builds a device amrex::Abort may compile away. Latch the
  // first error until the next mandatory host audit.
  amrex::Gpu::DeviceScalar<int> failure{0};
  Device<Chord> chords;
  Device<int> starts, incidents;
  Device<Column> through;
  Device<Ridge> ridges;
  Device<Lever> lever;
  Device<double> torque;
  Device<Response> angularMetrics, axialMetrics;
  Device<State> old, next;
  Relax model;
  Device<Stress> tensors, buffer;
  Device<TensorJet> faceK, gradientK;
  amrex::Gpu::DeviceScalar<amrex::GpuArray<double, 2>> limits{
      amrex::GpuArray<double, 2>{1.e30, 0}};
  amrex::Gpu::DeviceScalar<double> worst{0.};
  amrex::Gpu::DeviceScalar<double> readback{0.}, wrap{0.};

  Flow(Layout const& plan, Host<State> const& initial, Relax law,
       bool bgk = false, SurfacePeer* transport = nullptr)
      : owner(plan.owner), peer(transport), grid(plan.grid),
        sectors(plan.sectors),
        rings(plan.phaseCounts.empty() ? Device<RingBand>{}
                                       : upload(plan.rings)),
        phaseCounts(plan.phaseCounts),
        phases(workspace<Span>(phaseCounts.size())),
        nodes(sites(plan, bgk, stressCount)), cuts(geometry(plan)),
        lookup(upload(plan.lookup)), rows(upload(plan.rows)),
        stencil(upload(plan.stencil)), entries(upload(plan.entries)),
        fragments(upload(plan.fragments)), beams(upload(plan.beams)),
        patches(upload(plan.patches)), direct(upload(plan.direct)),
        gradients(workspace<Gradient>(rows.size())),
        jets(workspace<Jet>(2 * patches.size())),
        raw(workspace<Ticket>(fragments.size())),
        systems(workspace<System>(jets.size())),
        correction(workspace<Column>(3 * patches.size())),
        applied(workspace<Column>(3 * jets.size())),
        chords(upload(plan.chords)), starts(upload(plan.starts)),
        incidents(upload(plan.incidents)),
        through(workspace<Column>(2 * chords.size())),
        ridges(upload(plan.ridges)),
        lever(upload(law.active() && !bgk ? leverEdges(plan) : Host<Lever>{})),
        torque(workspace<double>(2 * ridges.size())),
        angularMetrics(upload(plan.angularMetrics)),
        axialMetrics(upload(plan.axialMetrics)), old(upload(initial)),
        next(workspace<State>(bgk ? rows.size() : old.size())), model(law),
        tensors(workspace<Stress>(law.active() ? stressCount : 0)),
        buffer(workspace<Stress>(bgk ? 0 : tensors.size())),
        faceK(workspace<TensorJet>(law.active() ? jets.size() : 0)),
        gradientK(workspace<TensorJet>(law.active() ? rows.size() : 0)) {
    AMREX_ALWAYS_ASSERT((owner < 0 && !peer) || (owner >= 0 && peer && bgk));
    clearStress();
  }
  void clearStress() {
    if (model.active()) {
      auto* a = tensors.data();
      amrex::ParallelFor(int(tensors.size()),
                         [=] AMREX_GPU_DEVICE(int i) noexcept { a[i] = {}; });
    }
  }

  Exchange exchange(double angle, double spin, Scatter rule, Phase timing,
                    int trace) {
    auto const fixed = pose(0, 0, true);
    Exchange ex{0,
                aa.empty() ? nullptr : aa.data(),
                int(nodes.size()),
                false,
                0.,
                grid,
                rule,
                trace,
                failure.dataPtr(),
                {sectors, timing, angle, spin},
                {{fixed, fixed},
                 {pose(spin, angle, true), pose(spin, angle + spin, true)}},
                nodes.data(),
                cuts.data(),
                lookup.data(),
                peer ? 0 : grid.size(),
                patches.data(),
                beams.data(),
                fragments.data(),
                entries.data(),
                stencil.data(),
                rows.data(),
                direct.data(),
                gradients.data(),
                jets.data(),
                raw.data(),
                systems.data(),
                correction.data(),
                applied.data(),
                chords.data(),
                starts.data(),
                incidents.data(),
                through.data(),
                ridges.data(),
                lever.data(),
                torque.data(),
                angularMetrics.data(),
                axialMetrics.data(),
                old.data(),
                aa.empty() ? next.data() : old.data(),
                aa.empty() ? nullptr : next.data(),
                model,
                model.active() ? tensors.data() : nullptr,
                aa.empty() ? buffer.data() : tensors.data(),
                faceK.data(),
                gradientK.data(),
                limits.dataPtr()};
    // One shared phase per distinct pitch. Kernel arguments own their
    // values until the same stream has consumed them, without host waits.
    if (!phaseCounts.empty()) {
      ex.rings = rings.data();
      ex.phases = phases.data();
      auto* table = phases.data();
      for (int k = 0; k < int(phaseCounts.size()); ++k) {
        Span value(phaseCounts[k], timing, angle, spin);
        amrex::ParallelFor(
            1, [=] AMREX_GPU_DEVICE(int) noexcept { table[k] = value; });
      }
    }
    ex.exteriorChord = exteriorChord;
    ex.sharedArc = incidentCylinder && timing == Phase::Midpoint;
    ex.alignedCaps = ex.sharedArc && alignedCaps;
    if (!incident.empty()) {
      AMREX_ALWAYS_ASSERT(trace && rule == Scatter::S2);
      ex.incident = incident.data();
      ex.directions[0] = DirectionMap::make(-angle);
      ex.directions[1] = DirectionMap::make(angle);
    }
    return ex;
  }
  template <bool saveVariation = false> void traces(Exchange ex) {
    if (ex.trace || ex.method == Scatter::S2)
      amrex::ParallelFor(
          int(rows.size()),
          [=] AMREX_GPU_DEVICE(int i) noexcept { ex.differentiate(i); });
    int const count = peer ? 2 : 1, offset = peer ? owner : 0;
    amrex::ParallelFor(int(jets.size()) / count,
                       [=] AMREX_GPU_DEVICE(int i) noexcept {
                         ex.sample<saveVariation>(i * count + offset);
                       });
    if (peer)
      peer->predictions(ex);
  }
  // Use the same volume-weighted residual on all six components. The
  // reconstruction scratch is dead after streaming. No extra tensor table.
  // On a cap the same surface stencil acts on both stress and momentum.
  // Use two kernels per pass: all old rows are consumed before the
  // transpose can update the current AA slots, stress cache and macros.
  template <bool cap> void filter(Exchange ex, int pass) {
    auto* weights = taps.data();
    auto* tmp = high.data();
    double const rate = beta;
    amrex::ParallelFor(int(rows.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
      double scale = 1.;
      if (cap) {
        scale = weights[i * 19].scale(pass);
        if (scale == 0.) {
          tmp[i] = {};
          ex.gradientK[i].value = {};
          return;
        }
      }
      State const u = ex.next[ex.rows[i].site];
      State r{};
      Stress s{};
      for (int q = cap ? 0 : 1; q < 19; ++q) {
        auto const a = weights[19 * i + q];
        if (a.band < 0)
          continue;
        int const j = ex.rows[a.band].site;
        if (q)
          r = r + (ex.next[j] - u) * a.weight;
        if (cap)
          s.add(a.weight, ex.postK[ex.nodes[j].stress]);
      }
      tmp[i] = r * scale;
      if (cap) {
        Stress out{};
        out.add(scale, s);
        ex.gradientK[i].value = out;
      }
    });
    amrex::ParallelFor(int(rows.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
      // A row with zero forward weight can still be a target of its
      // neighbours. Retain one axial lattice spacing for the transpose.
      if (cap)
        if (pass >= 2 && weights[19 * i].distance >= 5.)
          return;
      int const id = ex.rows[i].site;
      auto const n = ex.nodes[id];
      auto pos = ex.grid.centre(n.index);
      auto p = ex.poseAt[n.side].after;
      State r{};
      Stress dk{};
      constexpr auto opp = d3q19::opposite;
      for (int q = 0; q < 19; ++q) {
        auto const a = weights[19 * i + q];
        if (a.band < 0)
          continue;
        auto const b = weights[19 * a.band + opp[q]];
        r = r + tmp[a.band] * (b.weight / ex.cuts[i].volume);
        if (cap)
          dk.add(-rate * b.weight / ex.cuts[i].volume,
                 ex.gradientK[a.band].value);
      }
      auto from = ex.next[id];
      r.r = 0;
      auto to = from - r * rate;
      ex.next[id] = to;
      if (cap)
        ex.outK[n.stress].add(1. - ex.mix, dk);
      auto m = native(from, pos, p), b = native(to, pos, p),
           ref = native({}, pos, p);
      YZ point{pos.y, pos.z};
      for (int q = 0; q < 19; ++q) {
        auto& target = ex.outgoing[ex.slot(id, q, !ex.reversed)];
        double const rest = post(ref, point, p, q);
        double value = target + (post(b, point, p, q) - post(m, point, p, q));
        if (!(value + rest > 0 && value + rest < 1))
          amrex::Gpu::Atomic::CAS(ex.failure, 0, 8);
        if (cap) {
          value += kinetic(dk, b, q);
          if (!(value + rest > 0 && value + rest < 1))
            amrex::Gpu::Atomic::CAS(ex.failure, 0, 8);
        }
        target = value;
      }
    });
  }
  void passAndRidge(Exchange ex) {
    int const count = peer ? 2 : 1, offset = peer ? owner : 0;
    if (!through.empty())
      amrex::ParallelFor(int(through.size()) / count,
                         [=] AMREX_GPU_DEVICE(int i) noexcept {
                           ex.pass(i * count + offset);
                         });
    amrex::ParallelFor(
        int(torque.size()) / count,
        [=] AMREX_GPU_DEVICE(int i) noexcept { ex.ridge(i * count + offset); });
  }

  void balanceAndRealize(Exchange ex) {
    int const count = peer ? 2 : 1, offset = peer ? owner : 0;
    auto* err = worst.dataPtr();
    if (peer)
      peer->constraints(ex);
    if (owner != 0)
      amrex::ParallelFor(
          int(patches.size()),
          [=] AMREX_GPU_DEVICE(int i) noexcept { ex.balance(i, err); });
    if (peer)
      peer->multipliers(ex);
    auto* check = readback.dataPtr();
    amrex::ParallelFor(int(jets.size()) / count,
                       [=] AMREX_GPU_DEVICE(int i) noexcept {
                         ex.realize(i * count + offset, check);
                       });
    if (peer)
      peer->readback(ex);
    if (owner != 0)
      amrex::ParallelFor(
          int(patches.size()),
          [=] AMREX_GPU_DEVICE(int i) noexcept { ex.checkPair(i, check); });
  }

  // An external stator adapter must convert regularized post-collision
  // rows to arrivals before applying its correction to the level.
  template <bool externalStator = false>
  void advance(int step, double spin, Scatter rule, Phase timing, int trace,
               double initial) {
    auto ex = exchange(initial + step * spin, spin, rule, timing, trace);
    if (externalStator)
      AMREX_ALWAYS_ASSERT(ex.outgoing && !rows.empty() &&
                          (!peer || ex.incident));
    ex.tick = step + 1;
    ex.regularize = capped;
    ex.reversed = step % 2;
    ex.mix = step ? mix : 0.;
    if (!patches.empty()) {
      traces(ex);
      passAndRidge(ex);
      int const count = peer ? 2 : 1, offset = peer ? owner : 0;
      amrex::ParallelFor(int(jets.size()) / count,
                         [=] AMREX_GPU_DEVICE(int i) noexcept {
                           ex.collide(i * count + offset);
                         });
      balanceAndRealize(ex);
    }
    auto* external = wrap.dataPtr();
    if (!externalStator && owner != 1)
      amrex::ParallelFor(
          2 * grid.nx * (grid.ny + grid.nz),
          [=] AMREX_GPU_DEVICE(int i) noexcept { ex.periodic(i, external); });
    if (ex.outgoing) {
      amrex::ParallelFor(int(nodes.size()),
                         [=] AMREX_GPU_DEVICE(int i) noexcept {
                           if (!externalStator || ex.nodes[i].side)
                             ex.full<true>(i);
                         });
      if (!rows.empty())
        amrex::ParallelFor(int(rows.size()),
                           [=] AMREX_GPU_DEVICE(int i) noexcept {
                             ex.stream<true, externalStator>(ex.rows[i].site);
                           });
    } else {
      amrex::ParallelFor(int(nodes.size()),
                         [=] AMREX_GPU_DEVICE(int i) noexcept { ex.full(i); });
      if (!rows.empty())
        amrex::ParallelFor(int(rows.size()),
                           [=] AMREX_GPU_DEVICE(int i) noexcept {
                             ex.stream(ex.rows[i].site);
                           });
    }
    // Apply -beta V^-1 L^T D L. The diagonal taper D belongs between
    // the two factors to preserve affine data, momentum and axial torque.
    // Each cell belongs to at most 19 projections, so beta=0.1 leaves
    // every linear amplification factor in [-0.9,1].
    if (!taps.empty()) {
      if (capped) {
        for (int pass = 0; pass < 4; ++pass)
          filter<true>(ex, pass);
      } else
        filter<false>(ex, 0);
    }
    if (aa.empty()) {
      old.swap(next);
      tensors.swap(buffer);
    }
  }
};
} // namespace lbm3d::sliding::pgram
#endif
