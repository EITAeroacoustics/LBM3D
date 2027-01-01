#include <PgramRevolution.H>
#include <PgramLayout.H>
#include "PgramAllCheck.H"
#include <AMReX.H>
#include <AMReX_ParmParse.H>
#include <array>
#include <iomanip>
#include <iostream>
#include <map>

namespace {
using namespace lbm3d::sliding::pgram;
using amrex::IntVect;
using lbm3d::sliding::Meridian;
constexpr double pi = 2 * Meridian::halfPi;

void check(bool ok, char const* msg) {
  if (!ok)
    throw std::runtime_error(msg);
}

double peak(Vec x) {
  return std::max({std::abs(x.x), std::abs(x.y), std::abs(x.z)});
}

double error(Moments a, Moments b) {
  return std::max(std::abs(a.volume - b.volume), peak(a.first - b.first));
}

// An independent volume integral of the inscribed polygonal frusta.
double chordalVolume(Meridian m, int sectors) {
  double sum = 0;
  int const n = m.intervals(0);
  for (int i = 0; i < n; ++i) {
    auto const a = m.point(0, double(i) / n), b = m.point(0, double(i + 1) / n);
    sum += (b.x - a.x) * (a.r * a.r + a.r * b.r + b.r * b.r);
  }
  return sum * sectors * std::sin(2 * pi / sectors) / 6;
}

using CellSweeps = std::map<std::pair<IntVect, int>, Moments>;

// Independently account for the complete prism in both orientations,
// including origins outside the convex region on both ends of the hop.
void verifyTransit(RevolutionMesh const& mesh, int shape,
                   std::map<IntVect, Moments> const& cells,
                   CellSweeps const& single,
                   std::vector<std::array<Moments, 19>> const& outgoing) {
  auto const paths = transits(mesh);
  check(!paths.empty(), "closed mesh missed all short chords");
  std::vector<std::array<Moments, 19>> twice(mesh.panels.size());
  CellSweeps incoming;
  // Single exterior arrivals are the time reversals of the interior
  // departures. Account for a through path only once at its origin.
  for (auto const& [key, m] : single) {
    Vec const d = displacement(key.second);
    IntVect const end = key.first + IntVect(int(d.x), int(d.y), int(d.z));
    incoming[{end, lbm3d::d3q19::opposite[key.second]}] += translated(m, d);
  }
  for (auto const& t : paths) {
    int const r = lbm3d::d3q19::opposite[t.q];
    Vec const d = displacement(t.q);
    check(t.q < r && t.amount.volume > 0 &&
              dot(mesh.panels[t.entry].plane.normal, d) < 0 &&
              dot(mesh.panels[t.exit].plane.normal, d) > 0,
          "invalid transit orientation");
    Vec const centre = lower(t.iv) + Vec{.5, .5, .5};
    check(peak(t.amount.first / t.amount.volume - centre) <= .5 + 1.e-11,
          "transit origin outside declared cell");
    auto const reverse = translated(t.amount, d);
    for (int f : {t.entry, t.exit}) {
      twice[f][t.q] += t.amount;
      twice[f][r] += reverse;
    }
    incoming[{t.iv, t.q}] += t.amount;
    incoming[{t.iv + IntVect(int(d.x), int(d.y), int(d.z)), r}] += reverse;
  }
  double worst = 0;
  for (std::size_t f = 0; f < mesh.panels.size(); ++f) {
    auto const& p = mesh.panels[f];
    for (int q = 1; q < 19; ++q) {
      Vec const d = displacement(q);
      double const projection = dot(p.plane.normal, d);
      double const v = p.area * std::abs(projection);
      Moments total = twice[f][q];
      total += projection >= 0
                   ? outgoing[f][q]
                   : translated(outgoing[f][lbm3d::d3q19::opposite[q]], d * -1);
      double const e = error(total, {v, (p.centre - d * .5) * v});
      if (!(e < 1.e-11)) {
        std::cerr << "PG_TRANSIT_OPEN shape=" << shape << " panel=" << f
                  << " q=" << q << " volume=" << total.volume
                  << " expected=" << v << " error=" << e << '\n';
        throw std::runtime_error("incomplete single and double crossing prism");
      }
      worst = std::max(worst, e);
    }
  }
  // All exterior portions that never intersect the surface must be
  // identical viewed from departure or, in reverse, from arrival.
  auto direct = [&](IntVect iv, int q) {
    Moments m{1, lower(iv) + Vec{.5, .5, .5}};
    auto subtract = [&](Moments h) {
      m.volume -= h.volume;
      m.first = m.first - h.first;
    };
    auto const c = cells.find(iv);
    if (c != cells.end())
      subtract(c->second);
    auto const hit = incoming.find({iv, q});
    if (hit != incoming.end())
      subtract(hit->second);
    return m;
  };
  for (auto const& row : incoming) {
    auto const [iv, q] = row.first;
    Vec const d = displacement(q);
    IntVect const end = iv + IntVect(int(d.x), int(d.y), int(d.z));
    auto const a = direct(iv, q), b = direct(end, lbm3d::d3q19::opposite[q]);
    check(a.volume >= -2.e-12 && b.volume >= -2.e-12 &&
              error(translated(a, d), b) < 1.e-11,
          "exterior direct volume or first moment does not close");
  }
  std::cout << "PG_TRANSIT shape=" << shape << " fragments=" << paths.size()
            << " prism_error=" << worst << '\n';
}

// Independent wall-style tessellation control. Cut each planar facet by
// the Cartesian mesh before sweeping. A facet lying on an integer plane
// belongs to exactly one cell (lower face included).
template <class F> void voxelSurfels(Surfel const& p, F emit) {
  auto const b = bounds({p.vertices});
  auto cells = b.cells();
  for (int a = 0; a < 3; ++a)
    if (cells.bigEnd(a) < cells.smallEnd(a))
      cells.setBig(a, cells.smallEnd(a));
  for (amrex::BoxIterator it(cells); it.ok(); ++it) {
    Face part = p.vertices;
    for (int a = 0; a < 3; ++a)
      for (int d : {-1, 1}) {
        if (part.empty())
          break;
        auto const plane = coordinate(a, it()[a] + (d > 0), d);
        Face kept;
        Vec x = part.back();
        double h = plane.value(x);
        for (Vec y : part) {
          double const g = plane.value(y);
          if ((h < 0 && g > 0) || (h > 0 && g < 0)) {
            Vec w = x + (y - x) * (h / (h - g));
            w = w - plane.normal * plane.value(w);
            kept.push_back(w);
          }
          if (g <= 0)
            kept.push_back(y);
          x = y;
          h = g;
        }
        part.swap(kept);
      }
    auto s = measureSurfel(std::move(part), p.plane);
    if (s.area > 0)
      emit(it(), s);
  }
}

// Compare individual (facet, direction, departure cell) integrals, not
// just aggregate volume. Opposite errors must not cancel in this test.
void verifySurfels(RevolutionMesh const& mesh, int shape) {
  double worst = 0;
  int count = 0;
  std::vector<std::pair<double, double>> ring;
  for (auto const& p : mesh.panels) {
    Moments area;
    CellSweeps parts;
    voxelSurfels(p, [&](IntVect owner, Surfel const& s) {
      ++count;
      auto const c = lower(owner) + Vec{.5, .5, .5};
      for (Vec x : s.vertices)
        check(peak(x - c) <= .5 + 1.e-13, "surfel vertex outside owner");
      area += {s.area, s.centre * s.area};
      for (int q = 1; q < 19; ++q)
        mesh.intersections(s, q,
                           [&](IntVect iv, Moments m) { parts[{iv, q}] += m; });
      // Unwrap one cylindrical cross-section, independent of the
      // projection on the parent chord. Each cut has its own arc.
      if (shape || owner[0] != 0)
        return;
      auto const extent = bounds({s.vertices});
      if (extent.hi.x > .5 && extent.lo.x <= .5) {
        double lo = 2 * pi, hi = 0;
        for (Vec v : s.vertices) {
          double t = std::atan2(v.z, v.y);
          if (t < 0 || (t == 0 && p.centre.z < 0))
            t += 2 * pi;
          lo = std::min(lo, t);
          hi = std::max(hi, t);
        }
        if (hi > lo)
          ring.emplace_back(lo, hi);
      }
    });
    worst = std::max(worst, error(area, {p.area, p.centre * p.area}));
    for (int q = 1; q < 19; ++q)
      mesh.intersections(p, q, [&](IntVect iv, Moments m) {
        auto& r = parts[{iv, q}];
        worst = std::max(worst, error(r, m));
        r = {};
      });
    for (auto const& entry : parts)
      worst = std::max(worst, error(entry.second, {}));
  }
  check(count > int(mesh.panels.size()) && worst < 1.e-11,
        "voxel surfel partition failed");
  std::cout << "PG_SURFEL " << shape << " " << mesh.panels.size() << " "
            << count << " " << worst << '\n';
  // In one band the area per unit azimuth is constant, including the
  // polar triangles. Use the actual areas on both sides for reciprocity.
  for (double fraction : {0., .375, -.375}) {
    Span const arc(mesh.count, Phase::Start, 2 * pi * fraction / mesh.count,
                   0.);
    int maximum = 0;
    for (int i = 0; i < int(mesh.panels.size()); ++i) {
      double matched = 0;
      int partners = 0;
      for (int j = 0; j < 3; ++j) {
        if (arc.part(j) <= 0)
          continue;
        ++partners;
        int const g = arc.peer(i, j, 0);
        check(arc.peer(g, j, 1) == i, "nonreciprocal surfel pairing");
        double const w = g == i ? 1 - std::abs(fraction) : std::abs(fraction);
        check(std::abs(arc.part(j) - w) < 1.e-13, "wrong area fraction");
        matched += arc.part(j) * mesh.panels[g].area;
      }
      check(std::abs(matched - mesh.panels[i].area) < 1.e-12,
            "surfel area is not conserved");
      maximum = std::max(maximum, partners);
    }
    check(maximum == (fraction == 0 ? 1 : 2),
          "unexpected instantaneous overlap count");
  }
  if (shape != 0)
    return;
  check(!ring.empty(), "missing cylindrical ring");
  std::sort(ring.begin(), ring.end());
  double end = 0;
  for (auto const& r : ring) {
    check(std::abs(r.first - end) < 1.e-13, "open ring");
    end = r.second;
  }
  check(std::abs(end - 2 * pi) < 1.e-13, "incomplete ring");
  for (double angle : {0., pi / mesh.count, -pi / mesh.count}) {
    int maximum = 0;
    for (auto [a, b] : ring) {
      int partners = 0;
      double width = 0;
      for (auto [c, d] : ring)
        for (int k = -1; k <= 1; ++k) {
          double const shift = angle + k * (2 * pi);
          double const w = std::min(b, d + shift) - std::max(a, c + shift);
          if (w > 0) {
            width += w;
            // Ignore endpoint roundoff for the count only. Integrate all
            // widths.
            if (w > 32 * std::numeric_limits<double>::epsilon() * (2 * pi))
              ++partners;
          }
        }
      check(std::abs(width - (b - a)) < 1.e-13, "incomplete sliding overlap");
      maximum = std::max(maximum, partners);
    }
    std::cout << "PG_SURFEL_RING " << angle << " " << ring.size() << " "
              << maximum << '\n';
    check(angle == 0 ? maximum == 1 : maximum > 2,
          "unexpected voxel-cut overlap count");
  }
}

void verify(int shape, int sectors) {
  Meridian const m{shape, 5};
  RevolutionMesh mesh(m, sectors);
  verifySurfels(mesh, shape);
  amrex::Box const domain({-5, -7, -7}, {4, 6, 6});
  auto wrap = [&](IntVect cell) {
    if (!shape)
      cell[0] =
          domain.smallEnd(0) +
          (cell[0] - domain.smallEnd(0) + domain.length(0)) % domain.length(0);
    return cell;
  };
  CellSweeps swept;
  std::vector<std::array<Moments, 19>> outgoing(mesh.panels.size());
  Vec normal{};
  double measure = 0;
  int prisms = 0;
  for (std::size_t i = 0; i < mesh.panels.size(); ++i) {
    auto const& p = mesh.panels[i];
    normal = normal + p.plane.normal * p.area;
    measure += p.area * p.plane.offset / (shape ? 3 : 2);
    for (int q = 1; q < 19; ++q) {
      Moments total;
      mesh.intersections(i, q, [&](IntVect cell, Moments h) {
        total += h;
        IntVect const key = wrap(cell);
        swept[{key, q}] += translated(h, lower(key) - lower(cell));
      });
      outgoing[i][q] = total;
      // At R=5 and 32 sectors these unit extrusions lie wholly inside:
      // normal incidence on a cylinder cap or a polar band, and near
      // radial incidence away from the axis. Check before merging panels.
      Vec const d = displacement(q);
      double const projection = dot(p.plane.normal, d);
      if (dot(d, d) != 1 || projection < .8)
        continue;
      if (d.x != 0) {
        if (!m.smooth() && shape != 2)
          continue;
      } else if (std::any_of(p.vertices.begin(), p.vertices.end(),
                             [](Vec v) { return std::hypot(v.y, v.z) < 2; })) {
        continue;
      }
      double const vol = projection * p.area;
      if (!(error(total, {vol, (p.centre - d * .5) * vol}) < 1.e-11)) {
        std::cerr << "PG_PRISM shape=" << shape << " panel=" << i << " q=" << q
                  << " volume=" << total.volume << " expected=" << vol << '\n';
        throw std::runtime_error("panel sweep volume or centroid mismatch");
      }
      ++prisms;
    }
  }
  check(prisms > 0 && peak(normal) < 1.e-10,
        "missing prism checks or open surface");
  std::map<IntVect, Moments> cells;
  double volume = 0;
  for (amrex::BoxIterator it(domain); it.ok(); ++it) {
    auto const p = mesh.cell(it());
    volume += p.volume;
    cells[it()] = p;
  }
  check(std::abs(measure - volume) < 2.e-10 &&
            std::abs(chordalVolume(m, sectors) - volume) < 2.e-10,
        "oriented surface, frusta and cell volume disagree");
  if (shape)
    verifyTransit(mesh, shape, cells, swept, outgoing);
  double worst = 0;
  for (auto const& [cell, value] : cells) {
    for (int q = 1; q < 19; ++q) {
      Vec const d = displacement(q);
      IntVect const target = wrap(cell + IntVect(int(d.x), int(d.y), int(d.z)));
      Moments a = value,
              b = domain.contains(target) ? cells.at(target) : Moments{};
      auto sub = [](Moments& x, Moments y) {
        x.volume -= y.volume;
        x.first = x.first - y.first;
      };
      sub(a, swept[{cell, q}]);
      sub(b, swept[{target, lbm3d::d3q19::opposite[q]}]);
      double const e = error(translated(a, lower(target) - lower(cell)), b);
      if (!(a.volume >= -2.e-12 && b.volume >= -2.e-12 && e < 1.e-11)) {
        std::cerr << "PG_OPEN shape=" << shape << " cell=" << cell << " q=" << q
                  << " target=" << target << " direct=" << a.volume
                  << " reverse=" << b.volume << " error=" << e << '\n';
        throw std::runtime_error("first moment or direction volume open");
      }
      worst = std::max(worst, e);
    }
  }
  std::cout << "PG_MESH shape=" << shape << " panels=" << mesh.panels.size()
            << " volume=" << volume << " closure=" << worst
            << " prisms=" << prisms << '\n';
}

// Mixed derivative at rest. Evaluate both populations at their own old
// lattice sites and both lever arms at the next pose. The unit-density
// reference cancels in the odd difference in momentum.
using Flux = std::array<double, 5>;
Flux components(lbm3d::sliding::Balance v) { return {v.m, v.x, v.y, v.z, v.l}; }

Flux pairFlux(Vec mid, int q, double omega, Vec j, double rho = 1.) {
  using namespace lbm3d::sliding;
  auto const before = pose(omega, 0, true), after = pose(omega, omega, true);
  auto ray = [&](int i) {
    auto const d = displacement(i);
    auto const a = mid - d * .5, b = mid + d * .5;
    YZ const x{a.y, a.z};
    auto const u = before.toLocal({j.y, j.z}, x);
    double const f = post({rho, j.x, u.y, u.z}, x, before, i);
    return arrival(after, {b.y, b.z}, i) * f;
  };
  auto const v = ray(q) + ray(lbm3d::d3q19::opposite[q]) * -1.;
  return components(v);
}

void mixedDerivative() {
  double coarse = 0, worst = 0;
  for (int q = 1; q < 19; ++q) {
    Vec const d = displacement(q);
    Vec const mid = Vec{.5, -1.5, 2.5} + d * .5;
    Vec const arm{0, -mid.z, mid.y};
    double const bq = dot(arm, d);
    for (Vec j : {Vec{1, 0, 0}, Vec{0, 1, 0}, Vec{0, 0, 1}}) {
      // Independent first-order limit of a forward/reverse ticket.
      double const w = 6 * lbm3d::sliding::weight(q);
      double const hq = dot(d, j), even = dot(arm, j) - 3 * bq * hq;
      Vec const mom = (d * even + arm * hq) * w;
      Flux const expected{
          .5 * w * (d.y * j.z - d.z * j.y), mom.x, mom.y, mom.z,
          w * (bq * even +
               hq * (dot(arm, arm) - .25 * (d.y * d.y + d.z * d.z)))};
      auto difference = [&](double h) {
        Flux a{};
        for (int s : {-1, 1}) {
          Response response{};
          response.link(Motion(s * h, Phase::Integrated), mid, q, 1.);
          for (int t : {-1, 1}) {
            auto const v = pairFlux(mid, q, s * h, j * (t * h));
            auto const still = pairFlux(mid, q, 0, j * (t * h));
            auto const base = pairFlux(mid, q, s * h, {});
            auto const rest = pairFlux(mid, q, 0, {});
            auto const measured =
                components(response.evaluate(0., j * (t * h)));
            for (int k = 0; k < 5; ++k) {
              check(std::abs(measured[k] -
                             (v[k] - still[k] - base[k] + rest[k])) < 1.e-12,
                    "finite-angle ray response mismatch");
              a[k] += (s * t) * v[k] / (4 * h * h);
            }
          }
        }
        return a;
      };
      auto const a = difference(1. / 64), b = difference(1. / 128),
                 c = difference(1. / 256);
      for (int k = 0; k < 5; ++k) {
        double const extrapolated = (a[k] - 20 * b[k] + 64 * c[k]) / 45;
        double const e = std::abs(extrapolated - expected[k]);
        if (!(e < 2.e-9)) {
          std::cerr << "PG_MIXED_FAIL q=" << q << " row=" << k
                    << " expected=" << expected[k]
                    << " measured=" << extrapolated << '\n';
          throw std::runtime_error("mixed rotation response mismatch");
        }
        coarse = std::max(coarse, std::abs(a[k] - expected[k]));
        worst = std::max(worst, e);
      }
    }
  }
  check(worst < coarse, "mixed differences did not improve");
  std::cout << "PG_MIXED coarse=" << coarse << " extrapolated=" << worst
            << '\n';
}

// Reconstruct each source column from the final tables used in stream.
// A small absolute pre-reconciliation error can be larger than a whole
// sliver. Check both relative coverage and the offset used by the slope.
void verifyColumns(Layout const& p) {
  constexpr auto op = lbm3d::d3q19::opposite;
  double v = 0, m = 0, rev = 0, through = 0;
  std::map<std::pair<int, int>, double> paths;
  for (auto const& c : p.chords) {
    paths[{p.find(c.sourceIndex, 0), c.q}] += c.volume;
    paths[{p.find(c.targetIndex, 0), op[c.q]}] += c.volume;
  }
  for (auto const& row : p.rows) {
    auto const a = p.nodes[row.site];
    Moments out[19]{};
    for (int j = row.begin; j < row.end; ++j) {
      auto const& e = p.entries[j];
      auto const& h = p.fragments[e.piece];
      int const q = p.beams[e.beam].q;
      auto x = a.side ? h.point : h.point + displacement(q);
      out[a.side ? q : op[q]] += Moments{h.volume, (x - a.position) * h.volume};
    }
    for (int q = 0; q < 19; ++q) {
      auto const d = p.direct[19 * a.band + q];
      check(d.volume >= 0 && (d.volume > 0 || dot(d.offset, d.offset) == 0),
            "nonphysical direct measure");
      out[q] += Moments{d.volume, d.offset};
      v = std::max(v, std::abs(out[q].volume - a.volume) / a.volume);
      m = std::max(m, std::sqrt(dot(out[q].first, out[q].first)) / a.volume);
      int const b = p.find(p.grid.move(a.index, q), a.side);
      Moments opposite{};
      if (b >= 0) {
        int const k = p.nodes[b].band;
        auto const r = k < 0 ? Portion{1, {}} : p.direct[19 * k + op[q]];
        auto const offset = p.nodes[b].position - displacement(q) - a.position;
        opposite = {r.volume, r.offset + offset * r.volume};
      }
      rev = std::max(rev, error(Moments{d.volume, d.offset}, opposite));
    }
  }
  for (auto const& [key, amount] : paths) {
    auto const& [l, q] = key;
    int const k = p.nodes[l].band;
    through =
        std::max(through, amount - (k < 0 ? 1. : p.direct[k * 19 + q].volume));
  }
  std::cout << "PG_COLUMNS volume=" << v << " moment=" << m
            << " reverse=" << rev << " short_excess=" << through << std::endl;
  check(v < 1.e-8 && m < 1.e-8 && rev < 1.e-11 && through < 1.e-11,
        "final Pgram column closure failed");
}

// Independent time integral of Euler momentum, pressure and axial torque.
// Rotate the centroid and the area vector instead of reusing harmonics.
using Wide = std::array<long double, 5>;
Wide eulerChange(Patch const& face, double spin, Phase phase, Vec u,
                 double rho) {
  auto flux = [&](long double a) {
    auto const c = std::cos(a), s = std::sin(a);
    auto const r = face.centre, n = face.area;
    long double const y = c * r.y - s * r.z, z = s * r.y + c * r.z;
    long double const ny = c * n.y - s * n.z, nz = s * n.y + c * n.z;
    long double const m = rho * (u.x * n.x + u.y * ny + u.z * nz);
    long double const py = m * u.y + rho * ny / 3, pz = m * u.z + rho * nz / 3;
    return Wide{m, m * u.x + rho * n.x / 3, py, pz, y * pz - z * py};
  };
  auto const start = flux(0.);
  Wide change{};
  auto sample = [&](long double t, long double w) {
    auto const v = flux(t * spin);
    for (int k = 0; k < 5; ++k)
      change[k] += w * (v[k] - start[k]);
  };
  if (phase == Phase::Integrated) {
    // Four-point Gauss-Legendre on [0,1].
    for (int sign : {-1, 1}) {
      sample(.5L + sign * .43056815579702628761L, .17392742256872692869L);
      sample(.5L + sign * .16999052179242813240L, .32607257743127307131L);
    }
  } else {
    sample(phase == Phase::Start ? 0.L : .5L, 1.L);
  }
  return change;
}

// Directly stream a uniform complete rotor lattice at every occupied
// centre. No cut-link tables, cone partition, or moment cubature here.
void verifyBulk(Layout const& plan, double spin) {
  using namespace lbm3d::sliding;
  auto const from = pose(spin, 0, true), to = pose(spin, spin, true);
  double worst = 0;
  for (auto u : {Vec{}, Vec{.014, .026, -.013}, Vec{-.02, .01, .03}}) {
    double const rho = 1.017;
    Wide total{};
    long double volume = 0;
    for (auto const& a : plan.nodes)
      if (a.side) {
        auto const pos = plan.grid.centre(a.index);
        Balance net{rho - 1, rho * u.x, rho * u.y, rho * u.z,
                    rho * (pos.y * u.z - pos.z * u.y)};
        for (int q = 0; q < 19; ++q) {
          auto const origin = pos - displacement(q);
          YZ const r{origin.y, origin.z};
          auto v = from.toLocal({u.y, u.z}, r), zero = from.toLocal({}, r);
          double const incoming = post({rho, u.x, v.y, v.z}, r, from, q) -
                                  post({1, 0, zero.y, zero.z}, r, from, q);
          net = net + arrival(to, {pos.y, pos.z}, q) * (-incoming);
        }
        auto const physical = components(net);
        for (int k = 0; k < 5; ++k)
          total[k] += a.volume * physical[k];
        volume += a.volume;
      }
    auto const predicted = components(plan.bulk.evaluate(rho - 1, u));
    for (int k = 0; k < 5; ++k)
      worst =
          std::max(worst, std::abs(predicted[k] - double(total[k] / volume)));
  }
  std::cout << "PG_BULK spin=" << spin << " direct=" << worst << std::endl;
  check(worst < 1.e-13,
        "rotating full-cell residual disagrees with direct streaming");
}

// Reconstruct the response independently from arrival sites. Include both
// signs of a short chord, and remove the full-cell drift on the panel cone.
// Differentiate three independent affine fields using the actual
// same-side stencil. Test both fits without referring to their normal
// equations.
void verifyGradient(Layout const& plan) {
  double worst = 0.;
  for (auto const& r : plan.rows) {
    auto const a = plan.nodes[r.site];
    Vec gx{}, gy{}, gz{};
    for (int j = r.gradBegin; j < r.gradEnd; ++j) {
      auto const& t = plan.stencil[j];
      auto const& b = plan.nodes[t.site];
      check(a.side == b.side, "gradient crossed the sliding surface");
      auto const d = b.position - a.position;
      gx = gx + t.coefficient * d.x;
      gy = gy + t.coefficient * d.y;
      gz = gz + t.coefficient * d.z;
    }
    worst = std::max({worst, peak(gx - Vec{1, 0, 0}), peak(gy - Vec{0, 1, 0}),
                      peak(gz - Vec{0, 0, 1})});
  }
  check(!plan.rows.empty() && worst < 1.e-11, "inexact affine slope");
  std::cout << "PG_SLOPE " << plan.rows.size() << " " << worst << '\n';
}
void verifyMetrics(Layout const& plan, int shape, double spin, Phase phase) {
  check(plan.angularMetrics.size() == plan.patches.size() &&
            plan.axialMetrics.size() * plan.sectors == plan.patches.size(),
        "wrong angular or axial metric count");
  verifyGradient(plan);
  verifyColumns(plan);
  if (plan.sectors <= 32)
    verifyBulk(plan, spin);
  int const n = plan.sectors;
  Motion const motion(spin, phase);
  Wide sum{}, magnitude{};
  double worst = 0, mass = 0, kinetic = 0;
  auto variable = [&](int f) {
    auto const p = plan.patches[f].centre;
    return Vec{.01 + .003 * p.y, -.02 + .001 * p.x * p.z, .004 * p.z};
  };
  for (int f = 0; f < int(plan.patches.size()); ++f) {
    auto const& face = plan.patches[f];
    // Reuse the traversal for all 19 nodes, short chords and
    // arbitrary velocities. Do not reuse the source-side midpoint.
    auto visit = [&](auto add) {
      for (int i = face.first; i < face.end; ++i) {
        auto const& b = plan.beams[i];
        for (int k = b.first; k < b.end; ++k) {
          auto const& h = plan.fragments[k];
          add(h.outer, b.q, h.volume);
        }
      }
      for (int i = plan.starts[f]; i < plan.starts[f + 1]; ++i) {
        int const t = plan.incidents[i];
        auto const& h = plan.chords[std::abs(t) - 1];
        add(plan.find(h.targetIndex, 0), h.q, t > 0 ? h.volume : -h.volume);
      }
    };
    auto mid = [&](int target, int q) {
      return plan.grid.centre(plan.nodes[target].index) - displacement(q) * .5;
    };
    Response response{}, divergence{};
    Vec first{};
    visit([&](int target, int q, double volume) {
      response.link(motion, mid(target, q), q, volume);
      first =
          first + displacement(q) * (3 * lbm3d::sliding::weight(q) * volume);
    });
    response.removeSweep(motion, face.centre, face.area);
    double const cone = dot(face.area, face.centre) / 3;
    response.add(-cone, plan.bulk);
    double const m = peak(first - face.area * .5);
    check(m < 1.e-11, "incomplete half-step mass normal");
    mass = std::max(mass, m);
    auto edge = [&](int g, Response const& h, int sign) {
      divergence.add(sign, h);
      Vec const u = (variable(f) + variable(g)) * .5;
      double const drho = .0001 * (face.centre.x + plan.patches[g].centre.x);
      auto const value = components(h.evaluate(drho, u));
      for (int k = 0; k < 5; ++k) {
        sum[k] += sign * value[k];
        magnitude[k] += std::abs(value[k]);
      }
    };
    int const left = f % n ? f - 1 : f + n - 1;
    int const right = (f + 1) % n ? f + 1 : f + 1 - n;
    edge(right, plan.angularMetrics[f], 1);
    edge(left, plan.angularMetrics[left], -1);
    if (face.next / n != f / n)
      edge(face.next, plan.axialMetrics[f / n], 1);
    if (face.previous / n != f / n)
      edge(face.previous, plan.axialMetrics[face.previous / n], -1);
    for (int i = 0; i < 19; ++i) {
      auto const a = components(response.value[i]),
                 b = components(divergence.value[i]);
      for (int k = 0; k < 5; ++k) {
        double const e = std::abs(a[k] - b[k]);
        check(e < 1.e-11 * (1 + std::abs(a[k])), "open metric prefix");
        worst = std::max(worst, e);
      }
    }
    // In large layouts the coefficient check still covers every panel.
    // Sample two azimuths per band for the more costly direct oracle.
    if (n > 32 && f % n != 0 && f % n != n / 3)
      continue;
    auto oracle = [&](Vec u, double rho) {
      Wide a = eulerChange(face, spin, phase, u, rho);
      for (auto& v : a)
        v = -v;
      visit([&](int target, int q, double volume) {
        Vec const x = mid(target, q);
        auto const moving = pairFlux(x, q, spin, u, rho);
        auto const fixed = pairFlux(x, q, 0., u, rho);
        for (int k = 0; k < 5; ++k)
          a[k] += volume * (moving[k] - fixed[k]);
      });
      return a;
    };
    auto const rest = oracle({}, 1.);
    auto compare = [&](Flux const& actual, Wide const& ref, Flux const& bulk,
                       bool subtractRest) {
      for (int k = 0; k < 5; ++k) {
        long double const expected =
            ref[k] - (subtractRest ? rest[k] : 0.L) - cone * bulk[k];
        double const e = std::abs(actual[k] - expected);
        if (!(e < 1.e-11 * (1 + std::abs(expected)))) {
          std::cerr << "PG_RESPONSE_FAIL shape=" << shape << " spin=" << spin
                    << " panel=" << f << " component=" << k
                    << " expected=" << expected << " actual=" << actual[k]
                    << '\n';
          throw std::runtime_error("finite-angle panel flux mismatch");
        }
        kinetic = std::max(kinetic, e);
      }
    };
    for (int i = 0; i < 19; ++i)
      compare(components(divergence.value[i]),
              i ? oracle(displacement(i), 1.) : rest,
              components(plan.bulk.value[i]), false);
    auto uniform = [&](double drho, Vec u) {
      compare(components(divergence.evaluate(drho, u)), oracle(u, 1 + drho),
              components(plan.bulk.evaluate(drho, u)), true);
    };
    uniform(.001, {});
    uniform(-.004, {.019, -.027, .013});
    uniform(.003, {-.022, .015, .011});
  }
  long double ledger = 0;
  for (int k = 0; k < 5; ++k) {
    check(!spin || magnitude[k] > 0, "empty variable edge ledger");
    long double const defect =
        magnitude[k] ? std::abs(sum[k]) / magnitude[k] : 0;
    check(defect < 1.e-13L, "variable edge flux changed the global budget");
    ledger = std::max(ledger, defect);
  }
  std::cout << "PG_METRIC shape=" << shape << " mass_normal=" << mass
            << " prefix=" << worst << " variable=" << ledger << " spin=" << spin
            << " phase=" << int(phase) << " kinetic=" << kinetic << '\n';
}

void cuts(int shape, int scale) {
  Meridian const m{shape, 12. * scale};
  RevolutionMesh mesh(m, 80 * scale);
  double worst = 0, first = 0;
  int bad = 0, cut = 0;
  for (int i = -12 * scale; i < 12 * scale; ++i) {
    int const bound = int(std::ceil(m.maxRadius())) + 1;
    for (int j = -bound; j < bound; ++j)
      for (int k = -bound; k < bound; ++k) {
        Vec const x{i + .5, j + .5, k + .5};
        if (std::abs(std::hypot(x.y, x.z) - m.section(x.x)) >
            2. + std::sqrt(m.radius))
          continue;
        Moments ext{};
        auto const a = mesh.cell({i, j, k}, &ext);
        double const e = std::abs(a.volume + ext.volume - 1);
        double const f =
            peak(a.first - x * a.volume + (ext.first - x * ext.volume));
        if (a.volume > 0 && ext.volume > 0)
          ++cut;
        if (!(e <= 2.e-13 && f < 1.e-11) && ++bad < 6)
          std::cout << "PG_BAD " << i << " " << j << " " << k << " " << a.volume
                    << " " << ext.volume << " " << e << " " << f << std::endl;
        worst = std::max(worst, e);
        first = std::max(first, f);
      }
  }
  std::cout << "PG_CUT " << shape << ' ' << scale << ' ' << cut << ' ' << bad
            << ' ' << worst << ' ' << first << std::endl;
  check(!bad && cut > 0, "cut volumes or first moments incomplete");
}
void arcs() {
  double arcError = 0, closure = 0;
  for (int n : {8, 16, 32, 64}) {
    auto weight = [n](lbm3d::sliding::RingPhase h, int offset) {
      int const k = ((offset - h.base) % n + n) % n;
      return k == 0   ? h.left
             : k == 1 ? 1 - h.left - h.right
             : k == 2 ? h.right
                      : 0.;
    };
    for (double x : {-.1, .9, 3., -3.1, n - .2, -n - .3})
      for (double a : {-.8, 0., .8})
        for (Phase rule : {Phase::Start, Phase::Midpoint, Phase::Integrated}) {
          auto const f = match(rule, 2 * pi * x / n, 2 * pi * a / n, n);
          auto const r = match(rule, -2 * pi * x / n, -2 * pi * a / n, n);
          // Reference: overlap of periodic unit intervals at sample times.
          int const samples = rule == Phase::Integrated ? 4096 : 1;
          double const pitch = 2 * pi / n;
          Span span(n, rule, x * pitch, a * pitch);
          for (int side = 0; side < 2; ++side)
            for (int mode = 1; mode <= 2; ++mode) {
              double const s = 2 * std::sin(.5 * pitch) / pitch;
              double const scale = mode == 1 ? s : std::sin(pitch) / pitch;
              double fullX = 0, fullY = 0;
              for (int k = 0; k < 3; ++k) {
                auto const h = span.change[side][k];
                double const w = span.part(k);
                double const slot = span.weights.base + k;
                double const centre = std::remainder(slot - x, n);
                double u = 0, v = 0, refX = 0, refY = 0;
                for (int t = 0; t < samples; ++t) {
                  double const time =
                      rule == Phase::Start ? 0. : (t + .5) / samples;
                  double const begin = side ? 0. : centre;
                  double const lo =
                      mode * pitch * (std::max(centre, a * time) - .5 - begin);
                  double const hi =
                      mode * pitch * (std::min(centre, a * time) + .5 - begin);
                  if (hi > lo) {
                    u += std::sin(hi) - std::sin(lo);
                    v += std::cos(lo) - std::cos(hi);
                  }
                  double const angle = side ? a * time : 0.;
                  refX += std::sin(mode * pitch * (angle + .5)) -
                          std::sin(mode * pitch * (angle - .5));
                  refY += std::cos(mode * pitch * (angle - .5)) -
                          std::cos(mode * pitch * (angle + .5));
                }
                double const d = mode * pitch * scale * samples;
                double const qx = w * (mode == 1 ? h.x : h.xx),
                             qy = w * (mode == 1 ? h.y : h.xy);
                arcError =
                    std::max({arcError, std::abs(qx - (u - w * refX) / d),
                              std::abs(qy - (v - w * refY) / d)});
                fullX += qx;
                fullY += qy;
              }
              closure = std::max({closure, std::abs(fullX), std::abs(fullY)});
            }
          for (int j = 0; j < n; ++j) {
            double value = 0;
            for (int t = 0; t < samples; ++t) {
              double const time =
                  rule == Phase::Start ? 0. : (t + .5) / samples;
              double const delta = std::remainder(j - (x + a * time), n);
              value += std::max(0., 1 - std::abs(delta)) / samples;
            }
            double const w = weight(f, j);
            if (!(std::abs(value - w) < 2.e-8 && w >= -1.e-15 &&
                  std::abs(w - weight(r, -j)) < 1.e-14)) {
              std::cerr << "PG_PHASE rule=" << int(rule) << " n=" << n
                        << " x=" << x << " advance=" << a << " offset=" << j
                        << " weight=" << w << " expected=" << value
                        << " transpose=" << weight(r, -j) << '\n';
              throw std::runtime_error("wrong overlap or reverse mapping");
            }
          }
        }
  }
  std::cout << "PG_ARC harmonic=" << arcError << " closure=" << closure
            << std::endl;
  check(arcError < 2.e-8 && closure < 1.e-12, "arc moment partition mismatch");
}
} // namespace

int main(int argc, char** argv) {
  amrex::Initialize(argc, argv);
  std::cout << std::setprecision(16);
  check(!amrex::ParmParse("pg").contains("sweep_check"),
        "pg.sweep_check retired; use pg.all_check=1 pg.ring_sampling=1");
  int allCheck = 0;
  if (amrex::ParmParse("pg").query("all_check", allCheck)) {
    check(allCheck == 1, "invalid all-direction check");
    bool localRings = false;
    amrex::ParmParse("pg").query("ring_sampling", localRings);
    all_check::run(localRings);
    amrex::Finalize();
    return 0;
  }
  int scale = 0, shape = 1, layout = 0, stability = 0, pole = 1;
  amrex::ParmParse("pg").query("pole", pole);
  amrex::ParmParse("pg").query("stability", stability);
  amrex::ParmParse("pg").query("layout", layout);
  amrex::ParmParse("pg").query("scale", scale);
  amrex::ParmParse("pg").query("shape", shape);
  check(pole == 1 || (pole >= 2 && pole <= 4 && scale && layout &&
                      (shape == 1 || shape == 4)),
        "invalid polar layout");
  if (scale) {
    check(scale >= 1 && scale <= 3 && shape >= 1 && shape <= 5,
          "unsupported study");
    if (layout) {
      Grid const grid = stability ? Grid{48, 96, 96}
                                  : Grid{36 * scale, 48 * scale, 48 * scale};
      double spin = .001 / (scale * scale);
      int phase = int(Phase::Integrated);
      amrex::ParmParse("pg").query("spin", spin);
      amrex::ParmParse("pg").query("phase", phase);
      check(std::abs(spin) <= .002 && phase >= 0 && phase <= 2,
            "unsupported motion");
      Layout const plan(grid, {shape, stability ? 18. : 12. * scale},
                        stability ? 120 : 80 * scale, true, spin, Phase(phase),
                        pole);
      verifyMetrics(plan, shape, spin, Phase(phase));
      std::cout << "PG_DIRECT " << plan.rawScaled << ' ' << plan.negative
                << std::endl;
      std::cout << "PG_LAYOUT_CHECK " << shape << ' ' << scale << ' '
                << plan.minVolume << ' ' << plan.closure << ' '
                << plan.momentClosure << ' ' << plan.scaledClosure << ' '
                << plan.chords.size() << std::endl;
      check(plan.scaledClosure < 1.e-8 && plan.negative < 1.e-8,
            "direct volume error amplified in a small cell");
    } else
      cuts(shape, scale);
    amrex::Finalize();
    return 0;
  }
  arcs();
  mixedDerivative();
  for (int s = 0; s <= 5; ++s)
    verify(s, 32);
  auto small = [](int s, double spin, Phase rule) {
    verifyMetrics(Layout({16, 16, 16}, {s, 5.}, 32, true, spin, rule), s, spin,
                  rule);
  };
  for (double spin : {0., .001, -.001})
    small(1, spin, Phase::Integrated);
  for (int s = 1; s <= 5; ++s)
    verifyGradient(Layout({16, 16, 16}, {s, 5.}, 32, true, 0., Phase::Start, 1,
                          SlopeFit::Volume));
  small(2, .001, Phase::Midpoint);
  small(5, -.001, Phase::Start);
  amrex::Finalize();
}
