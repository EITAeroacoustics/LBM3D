// Research-only single-rank Pgram stepper.
#include "PgramPorts.H"
#include "Pgram3D.H"
#include <memory>
#include <Smagorinsky.H>
#include <AMReX.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Reduce.H>
#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>

namespace {
using namespace lbm3d::sliding::pgram;
using lbm3d::sliding::Meridian;
using lbm3d::sliding::pose;

bool solid(Vec r, double wallRadius) {
  return r.x * r.x + r.y * r.y + r.z * r.z < wallRadius * wallRadius;
}
// Independent angular impulse on a shell of complete fluid cells.
// Take both directions straight from the old AA storage before reflection.
// For a link x -> y=x+e in the rotating lattice the chord gives
// cos^2(theta) (x cross e) + cos(theta) sin(theta) (x dot y) in yz.
struct Shell {
  struct Pair {
    int a, b, q;
    double arm, radial;
  };
  Device<Pair> links;
  Device<double> flux;
  double radius = 0;
  void install(Layout const& l, double r) {
    radius = r * 7 / 6;
    Host<Pair> edges;
    for (int i = 0; i < int(l.nodes.size()); ++i) {
      auto a = l.nodes[i];
      auto x = l.grid.centre(a.index);
      if (solid(x, r) || !solid(x, radius))
        continue;
      AMREX_ALWAYS_ASSERT(a.band < 0 && a.volume == 1);
      for (int q = 1; q < 19; ++q) {
        auto y = shift(x, q);
        if (solid(y, radius))
          continue;
        int j = l.find(l.grid.move(a.index, q), a.side);
        AMREX_ALWAYS_ASSERT(j >= 0 && l.nodes[j].band < 0 &&
                            l.nodes[j].volume == 1);
        edges.push_back(
            {i, j, q, x.y * y.z - x.z * y.y, x.y * y.y + x.z * y.z});
      }
    }
    AMREX_ALWAYS_ASSERT(!edges.empty());
    links = upload(edges);
    flux = upload(Host<double>(edges.size()));
  }
  void sample(Flow const& flow, int step, double angle) {
    auto pair = links.data();
    auto dst = flux.data();
    auto data = flow.aa.data();
    auto size = amrex::Long(flow.nodes.size());
    auto c = std::cos(angle), s = std::sin(angle);
    amrex::ParallelFor(
        int(links.size()), [=] AMREX_GPU_DEVICE(int id) noexcept {
          constexpr auto opposite = lbm3d::d3q19::opposite;
          auto p = pair[id];
          auto left = size * p.q + p.a, right = size * opposite[p.q] + p.b;
          double a = data[step % 2 ? right : left],
                 b = data[step % 2 ? left : right];
          dst[id] += c * c * p.arm * (a + b) + c * s * p.radial * (a - b);
        });
  }
  double total() const {
    Host<double> h(flux.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, flux.begin(), flux.end(),
                     h.begin());
    long double balance = 0;
    for (double v : h)
      balance += v;
    return double(balance);
  }
};

// The half-link sphere is an independent acoustic fixture. Prepare the
// missing inbound AA slots before ordinary streaming, one writer per link.
// A covered site carries slots but cannot collide. Wall integrals are
// accumulated per link, then summed in fixed order only at audit times.
struct SphereWall {
  struct Link {
    int fluid, solid, q;
  };
  using Load = amrex::GpuArray<double, 10>;
  Shell shell;
  Device<Link> links;
  Device<Load> loads;
  void install(Flow& flow, Layout const& l, double wallRadius, double angular,
               double speed, bool audit) {
    if (audit)
      shell.install(l, wallRadius);
    Host<Link> boundary;
    Host<int> mask(l.nodes.size());
    Host<int> covered;
    for (int i = 0; i < int(l.nodes.size()); ++i) {
      auto n = l.nodes[i];
      auto r = l.grid.centre(n.index);
      if (solid(r, wallRadius)) {
        mask[i] = 1;
        covered.push_back(i);
      } else
        for (int q = 1; q < 19; ++q) {
          int o = lbm3d::d3q19::opposite[q];
          if (!solid(shift(r, o), wallRadius))
            continue;
          auto j = l.find(l.grid.move(n.index, o), n.side);
          AMREX_ALWAYS_ASSERT(
              j >= 0 && solid(l.grid.centre(l.nodes[j].index), wallRadius));
          mask[i] = 1;
          boundary.push_back({i, j, q});
        }
      if (mask[i])
        AMREX_ALWAYS_ASSERT(n.band < 0 && n.volume == 1);
    }
    for (auto const& a : l.stencil)
      AMREX_ALWAYS_ASSERT(mask[a.site] == 0);
    AMREX_ALWAYS_ASSERT(!boundary.empty() && !covered.empty());
    links = upload(boundary);
    loads = upload(Host<Load>(boundary.size(), Load{}));
    auto ids = upload(covered);
    auto* list = ids.data();
    auto* sites = flow.nodes.data();
    amrex::ParallelFor(int(ids.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
      sites[list[i]].band = Site::covered;
    });
    amrex::Gpu::streamSynchronize();
    std::cout << "PG_SPHERE " << covered.size() << " " << boundary.size() << " "
              << angular << " " << speed << std::endl;
  }
  void prepare(Flow& flow, int step, double spin, double angular, Phase phase) {
    auto ex = flow.exchange(step * spin, spin, Scatter::S2, phase, 1);
    if (!shell.links.empty())
      shell.sample(flow, step, spin);
    ex.reversed = step % 2;
    auto* list = links.data();
    auto* sum = loads.data();
    amrex::ParallelFor(int(links.size()), [=] AMREX_GPU_DEVICE(int k) noexcept {
      using namespace lbm3d::sliding;
      constexpr auto cx = lbm3d::d3q19::cx, cy = lbm3d::d3q19::cy,
                     cz = lbm3d::d3q19::cz;
      constexpr auto opp = lbm3d::d3q19::opposite;
      auto link = list[k];
      int const i = link.fluid, q = link.q, o = opp[q];
      auto n = ex.nodes[i];
      auto r = ex.grid.centre(n.index);
      auto p = ex.poseAt[n.side];
      YZ pos{r.y, r.z};
      double const sent = ex.emit(i, r, p.before, o);
      double const full =
          sent + post(native({}, r, p.before), pos, p.before, o);
      double const bounce = full - 6 * weight(o) * (angular - p.before.omega) *
                                       (-cy[o] * r.z + cz[o] * r.y);
      auto ref = native({}, r, p.after);
      double const cu = cy[q] * ref.uy + cz[q] * ref.uz;
      double const base =
          lbm3d::EquilibriumFromProjection(weight(q), cu, 1., 0., ref.uy,
                                           ref.uz) -
          lbm3d::GuoSourceFromProjection(cu, weight(q), cx[q], cy[q], cz[q],
                                         ref, p.after.force(ref, pos), 1.);
      double const back = bounce - base;
      auto free = column(p.after, shift(r, o), o),
           arrival = column(p.after, r, q);
      for (int j = 0; j < 5; ++j) {
        sum[k][j] += sent * free.a[j] - back * arrival.a[j];
        sum[k][5 + j] += full * free.a[j] - bounce * arrival.a[j];
      }
      ex.outgoing[ex.slot(link.solid, q, ex.reversed)] = back;
    });
  }
  Load total() const {
    Host<Load> data(loads.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, loads.begin(), loads.end(),
                     data.begin());
    Load t{};
    for (auto const& a : data)
      for (int j = 0; j < 10; ++j)
        t[j] += a[j];
    return t;
  }
};

struct Case {
  int sphere = 0;
  int wallRadius = 12, torque = 0;
  double angular = .001, speed = .04, factor = 1.;
  int trace = 1;
  int scale = 1, shape = 1, scatter = 2, phase = 2, paired = 1, steps = 0,
      uniform = 0;
  double spin = 0, initial = 0;
  int stability = 0, incident = 0;
  double pulse = 0;
  int wave = 0, tensor = 0;
  bool spot = false;
  Relax law{};
  Grid grid{};
  Meridian profile{};

  Case() {
    amrex::ParmParse p("pg");
    p.query("pulse", pulse);
    p.query("wave", wave);
    p.query("tensor", tensor);
    p.query("trace", trace);
    p.query("tau", law.tau);
    p.query("cs", law.cs);
    AMREX_ALWAYS_ASSERT((trace == 0 || trace == 1) &&
                        !p.contains("projection"));
    p.query("scale", scale);
    p.query("shape", shape);
    p.query("scatter", scatter);
    p.query("incident", incident);
    if (!p.query("phase", phase) && incident)
      // A single instantaneous overlap at mid-step keeps the angular
      // impulse centred. The populations still come from the start of the step.
      phase = int(Phase::Midpoint);
    p.query("paired", paired);
    p.query("uniform", uniform);
    p.query("stability", stability);
    AMREX_ALWAYS_ASSERT(incident == 0 || incident == 1);
    bool const studyPhase = phase == int(Phase::Integrated) || incident;
    AMREX_ALWAYS_ASSERT(!stability ||
                        (stability == 1 && uniform && scale == 1 && paired));
    AMREX_ALWAYS_ASSERT(scale >= 1 && scale <= 3 && shape >= 1 && shape <= 5 &&
                        scatter >= 0 && scatter <= 2 && phase >= 0 &&
                        phase <= 2 && (paired == 0 || paired == 1) &&
                        uniform >= 0 && uniform <= 3);
    AMREX_ALWAYS_ASSERT(
        law.tau > .5 && law.tau <= 1 && law.cs >= 0 && law.cs <= .16 &&
        (!law.active() || (trace && scatter == 2 && law.tau < 1)));
    int window = 96 * scale * scale;
    steps = 2 * window;
    p.query("steps", steps);
    spin = .001 / (scale * scale);
    p.query("spin", spin);
    p.query("initial", initial);
    AMREX_ALWAYS_ASSERT(std::isfinite(initial));
    AMREX_ALWAYS_ASSERT(!tensor || (tensor == 1 && law.active() && paired &&
                                    studyPhase && !uniform && !pulse && !wave));
    p.query("spot", spot);
    AMREX_ALWAYS_ASSERT(
        !spot || (pulse && !wave && shape == 2 && !p.contains("sphere")));
    if (p.query("sphere", sphere)) {
      AMREX_ALWAYS_ASSERT(
          sphere == 1 && !pulse && !wave && !tensor && !uniform && !stability &&
          scale == 1 && (shape == 1 || shape == 2) && studyPhase && trace &&
          scatter == 2 && initial == 0 && (spin == 0 || spin == .001) &&
          steps >= 1 && steps <= 6284);

      p.query("torque", torque);
      AMREX_ALWAYS_ASSERT(!torque || shape == 1);
      if (!torque) {
        AMREX_ALWAYS_ASSERT(!p.contains("wallradius") &&
                            !p.contains("angular") && !p.contains("speed") &&
                            !p.contains("surface"));
        grid = {48, 96, 96};
        profile = {shape, 18.};
        return;
      }
      AMREX_ALWAYS_ASSERT(torque == 1 || torque == 2);
      p.query("wallradius", wallRadius);
      p.query("angular", angular);
      p.query("speed", speed);
      AMREX_ALWAYS_ASSERT((wallRadius == 12 || wallRadius == 16 ||
                           wallRadius == 18 || wallRadius == 24) &&
                          (speed == 0 || speed == .04) &&
                          (angular == 0 || angular == .001));
      factor = wallRadius / 12.;
      if (torque == 2) {
        AMREX_ALWAYS_ASSERT(law.tau == .6 && law.cs == 0 && speed == 0 &&
                            angular == .001);
        angular = .000025;
        if (spin != 0)
          spin = angular;
      }
      angular /= factor * factor;
      spin /= factor * factor;
      speed /= factor;
      steps =
          torque == 2
              ? int(std::round(512 * factor * factor))
              : int(std::ceil(4 * Meridian::halfPi * 1000 * factor * factor));
      std::cout << "PG_STUDY torque " << wallRadius << " " << angular << " "
                << speed << " " << steps << std::endl;
      grid = {4 * wallRadius, 8 * wallRadius, 8 * wallRadius};
      int gap = 18;
      p.query("surface", gap);
      AMREX_ALWAYS_ASSERT(gap == 18 || gap == 20);
      profile = {1, gap * factor};
      return;
    }
    if (pulse || wave) {
      AMREX_ALWAYS_ASSERT(
          !uniform && !stability && scale == 1 && (shape == 1 || shape == 2) &&
          spin == .001 && initial == 0 && studyPhase && trace && scatter == 2 &&
          (wave ? (wave == 16 || wave == 24 || wave == 32 || wave == 96) &&
                      std::abs(pulse) == .0001 && steps == 256
                : std::abs(pulse) == .001 && steps == 240));
      grid = {wave ? 48 : 192, 96, 96};
      profile = {shape, 18.};
      return;
    }
    AMREX_ALWAYS_ASSERT(steps > 0 && steps <= (uniform ? 62832 : 2 * window) &&
                        std::abs(spin) <= .002);
    grid = {36 * scale, 48 * scale, 48 * scale};
    profile = {shape, double(12 * scale)};
    if (stability) {
      grid = {48, 96, 96};
      profile = {shape, 18.};
    }
  }

  // Same travelling shear as the existing uncut SI case 7. This function
  // is used for initial conditions and diagnostics only.
  State exact(Vec p, int t) const {
    if (sphere)
      return solid(p, wallRadius) ? State{} : State{0, 0, speed, 0};
    if (pulse) {
      double const a = (p.x + 46) / 3;
      // A displaced Gaussian envelope excites radial and azimuthal
      // variation on the disks. Compare to the identical uncut pulse.
      double const envelope =
          spot ? std::exp(-((p.y - 6) * (p.y - 6) + p.z * p.z) / 72.) : 1.;
      double const d = pulse * envelope *
                       (wave ? std::cos(4 * Meridian::halfPi * p.y / wave)
                             : std::exp(-.5 * a * a));
      double const u = d / std::sqrt(3.);
      return {d, wave ? 0 : (1 + d) * u, wave ? (1 + d) * (.04 + u) : 0, 0};
    }
    if (uniform == 1)
      return {};
    if (uniform == 2)
      return {0, .01, .026, -.013};
    if (uniform == 3)
      return {.001, 0, 0, 0};
    double const kx = 4 * Meridian::halfPi / grid.nx;
    double const ky = 4 * Meridian::halfPi / grid.ny;
    double const ux = .03 / scale, uy = .04 / scale;
    double const nu = (law.tau - .5) / 3, k2 = kx * kx + ky * ky;
    double const a =
        .02 / scale * std::exp(law.active() ? -k2 * t * nu : -k2 * t / 6);
    if (law.cs > 0) {
      double const w = std::sqrt(k2);
      double const b = a / (1 + law.cs * law.cs * w * (.02 / scale) *
                                    (-std::expm1(-k2 * t * nu)) / nu);
      double const phi = kx * (p.x - t * ux) + ky * (p.y - t * uy) + .37;
      return {0, ux + ky / w * b * std::cos(phi),
              uy - kx / w * b * std::cos(phi), b * std::sin(phi)};
    }
    return {0, ux, uy,
            a * std::sin(kx * (p.x - t * ux) + ky * (p.y - t * uy) + .37)};
  }

  int zone(Vec p) const {
    double const d = 2 * scale, rad = profile.radius;
    double const r = std::hypot(p.y, p.z);
    if (profile.smooth()) {
      double const level = std::hypot(p.x / rad, r / profile.equator());
      double const mu = level ? std::abs(p.x / rad) / level : 0.;
      return std::abs(level - 1) * rad > d ? 4
             : mu > .85                    ? 2
             : mu > .70                    ? 3
                                           : 1;
    }
    double const side = r - profile.line(p.x), dx = std::abs(p.x) - rad;
    return std::abs(dx) <= d && std::abs(side) <= d ? 3
           : dx < -d && std::abs(side) <= d         ? 1
           : side < -d && std::abs(dx) <= d         ? 2
                                                    : 4;
  }
};

struct Total {
  long double m = 0, x = 0, y = 0, z = 0, l = 0, nearWall = 0;
};

struct Norm {
  double volume = 0, energy = 0, peak = 0;
  void add(double v, double err) {
    volume += v;
    energy += v * err * err;
    peak = std::max(peak, err);
  }
};

Total measure(Case const& c, Layout const& l, Flow const& flow, int t,
              Total initial, Host<State>& state, SphereWall const& wall) {
  if (int code = flow.failure.dataValue()) {
    constexpr char const* message[] = {"",
                                       "singular pair",
                                       "pair imbalance",
                                       "nonpositive emission",
                                       "missing full donor",
                                       "unstable full cell",
                                       "unstable band cell",
                                       "unstable stress",
                                       "nonpositive BGK population"};
    amrex::Abort(message[code]);
  }
  AMREX_ALWAYS_ASSERT(state.size() == l.nodes.size());
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, flow.old.begin(), flow.old.end(),
                   state.begin());
  Norm stats[5]{};
  Norm band{};
  double density = 0;
  double maxSpeed = 0;
  std::size_t peakSite = 0;
  int excluded = 0;
  Total now{};
  Frame const frame{pose(c.spin, c.initial + t * c.spin, true), {}};
  for (std::size_t i = 0; i < state.size(); ++i) {
    auto const& n = l.nodes[i];
    Vec const point = n.side ? frame.world(n.position) : n.position;
    Vec const centre =
        n.side ? frame.world(l.grid.centre(n.index)) : l.grid.centre(n.index);
    if (c.sphere && solid(centre, c.wallRadius)) {
      ++excluded;
      continue;
    }
    auto const a = state[i], b = c.exact(point, t);
    double const v = n.volume;
    // Acoustic inputs describe the initial momentum, not a travelling
    // analytic solution. Use only the ports for wave errors.
    double const du = std::hypot(a.x / (1 + a.r) - b.x / (1 + b.r),
                                 a.y / (1 + a.r) - b.y / (1 + b.r),
                                 a.z / (1 + a.r) - b.z / (1 + b.r));
    AMREX_ALWAYS_ASSERT(std::isfinite(du) && a.r > -1);
    density = std::max(density, std::abs(a.r - b.r));
    if (c.uniform)
      maxSpeed = std::max(maxSpeed, std::hypot(a.x, a.y, a.z) / (1 + a.r));
    if (du > stats[0].peak)
      peakSite = i;
    stats[0].add(v, du);
    if (n.band >= 0)
      band.add(v, du);
    stats[c.zone(l.grid.centre(n.index))].add(v, du);
    now.m += v * a.r;
    now.x += v * a.x;
    now.y += v * a.y;
    now.z += v * a.z;
    now.l += v * (centre.y * a.z - centre.z * a.y);
    if (c.sphere && solid(l.grid.centre(n.index), wall.shell.radius))
      now.nearWall += centre.y * a.z - centre.z * a.y;
  }
  if (!t)
    initial = now;
  double const size = c.grid.size() - excluded;
  if (c.uniform)
    std::cout << "PG_UNIFORM " << t << ' ' << stats[0].peak << ' ' << density
              << ' ' << maxSpeed << std::endl;
  AMREX_ALWAYS_ASSERT(std::abs(stats[0].volume - size) < 1.e-11 * size);
  if (!c.pulse && c.paired) {
    if (t && !c.uniform && !c.sphere) {
      auto const& n = l.nodes[peakSite];
      auto const x = l.grid.centre(n.index);
      std::cout << "PG_PEAK_SITE " << t << " " << n.side << " " << x.x << " "
                << x.y << " " << x.z << " " << n.volume << " " << stats[0].peak
                << std::endl;
    }
    AMREX_ALWAYS_ASSERT(band.volume > 0);
    std::cout << "PG_BAND " << t << ' ' << band.volume << ' '
              << std::sqrt(band.energy / band.volume) << ' ' << band.peak << ' '
              << density << std::endl;
  }
  for (int z = 0; !c.pulse && z < 5; ++z) {
    auto const& a = stats[z];
    AMREX_ALWAYS_ASSERT(a.volume > 0);
    std::cout << "PG_ERROR " << t << ' ' << z << ' ' << a.volume << ' '
              << std::sqrt(a.energy / a.volume) << ' ' << a.peak << '\n';
  }
  if (c.sphere) {
    auto load = wall.total();
    now.m += load[0];
    now.x += load[1];
    now.y += load[2];
    now.z += load[3];
    now.l += load[4];
    if (!wall.shell.links.empty()) {
      auto transport = wall.shell.total();
      auto shell = now.nearWall - initial.nearWall;
      auto defect = shell + transport + load[4];
      std::cout << "PG_SHELL " << t << " " << shell << " " << transport << " "
                << load[4] << " " << defect << " "
                << (shell + transport + load[9]) << std::endl;
      AMREX_ALWAYS_ASSERT(std::abs(defect) < 1.e-11 * size &&
                          std::abs(shell + transport + load[9]) <
                              1.e-11 * size);
    }
    std::cout << "PG_WALL " << t;
    for (auto a : load)
      std::cout << " " << a;
    std::cout << std::endl;
  }
  auto const drift =
      std::max({std::abs(now.x - initial.x), std::abs(now.y - initial.y),
                std::abs(now.z - initial.z)}) /
      size;
  auto const mass = std::abs(now.m - initial.m) / size;
  auto const worst = flow.worst.dataValue();
  double const check = flow.readback.dataValue(),
               external = flow.wrap.dataValue() / size;
  auto const axial = (now.l - initial.l) / size - external;
  std::cout << "PG_READBACK " << t << ' ' << check << ' ' << external << ' '
            << (now.l - initial.l) / size << ' ' << axial << std::endl;
  std::cout << "PG_AUDIT " << t << ' ' << worst << ' ' << mass << ' ' << drift
            << ' ' << axial << std::endl;
  AMREX_ALWAYS_ASSERT(worst < 1.e-12 && check < 1.e-12 && mass < 1.e-11 &&
                      drift < 1.e-11 && std::abs(axial) < 1.e-11);
  return now;
}

template <class T> Host<T> download(Device<T> const& d) {
  Host<T> h(d.size());
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, d.begin(), d.end(), h.begin());
  return h;
}
// Exercise the same D3Q19 collision as the solver with an independent,
// spatially uniform non-equilibrium perturbation. Its gradient is zero.
void collisionCheck() {
  using namespace lbm3d::sliding;
  using namespace lbm3d;
  amrex::Gpu::DeviceScalar<double> maximum(0.);
  auto* result = maximum.dataPtr();
  auto const forward = pose(.001, .57, true),
             backward = pose(-.001, -.57, true);
  amrex::ParallelFor(12, [=] AMREX_GPU_DEVICE(int i) noexcept {
    constexpr auto x = d3q19::cx, y = d3q19::cy, z = d3q19::cz;
    Relax law{i % 3 == 0 ? .501527887 : .500144, i % 3 == 0 ? 0. : .16};
    Pose const frame = i < 6 ? backward : forward;
    double const volume = i % 6 < 3 ? 1. : .37;
    YZ const pos{5.5, -2.5};
    lbm3d::Moments const u{1.004, .022, .027, -.019};
    auto const force = frame.force(u, pos);
    auto r = frame.toLocal({0., 0.}, pos);
    lbm3d::Moments const rest{1., 0., r.y, r.z};
    double f[19];
    Stress d{};
    for (int q = 0; q < 19; ++q) {
      double const even = 1.e-5 * (i + 1) *
                          (x[q] * y[q] - 3 * y[q] * z[q] + 2 * x[q] * z[q] +
                           x[q] * x[q] - z[q] * z[q]);
      double const cu = x[q] * u.ux + y[q] * u.uy + z[q] * u.uz;
      double const eq =
          EquilibriumFromProjection(weight(q), cu, u.rho, u.ux, u.uy, u.uz);
      f[q] = 2 * eq - post(u, pos, frame, q) + even;
      double const cr = y[q] * rest.uy + z[q] * rest.uz;
      double const ref = 2 * EquilibriumFromProjection(weight(q), cr, 1., 0.,
                                                       rest.uy, rest.uz) -
                         post(rest, pos, frame, q);
      receive(d, q, volume * (f[q] - ref));
    }
    SmagorinskyRelaxation const model{law.tau, law.cs * law.cs};
    double const tau =
        model.EffectiveTau<true>(f, u, x.data(), y.data(), z.data(), force);
    Stress exact{};
    for (int q = 0; q < 19; ++q)
      receive(exact, q,
              PostCollisionPopulation<true>(f[q], weight(q), x[q], y[q], z[q],
                                            u, tau, force) -
                  post(u, pos, frame, q));
    Stress k = law.collide(d, 1. / volume, u, rest, pos, frame);
    Stress projected{};
    State low{};
    for (int q = 0; q < 19; ++q) {
      double const v = kinetic(k, u, q);
      receive(projected, q, v);
      low = low + State{v, v * x[q], v * y[q], v * z[q]};
    }
    projected.add(-1., exact);
    k.add(-1., exact);
    auto const e = magnitude(k) + magnitude(projected) + low.norm();
    amrex::Gpu::Atomic::Max(result,
                            e >= 0 && magnitude(exact) > 1.e-6 ? e : 1.);
  });
  auto error = maximum.dataValue();
  std::cout << "PG_KINETIC " << error << std::endl;
  AMREX_ALWAYS_ASSERT(error < 1.e-12);
}

// All components vary independently on either side. Manufacture the
// post-collision tensor only, never supply an exact field to a flow run.
using lbm3d::sliding::Stress;
Stress manufactured(Vec x, double r, int side) {
  double a = x.x / r, b = x.y / r, c = x.z / r;
  Stress k{};
  k.add(side ? -1.e-4 : 1.e-4,
        {1 + a * b + .2 * c, 2 + b * c - a, 3 + a * c + b, .2 + b * b - a * c,
         .5 + c * c + a * b, .7 + a * a - b * c});
  return k;
}
// Independent full-matrix reference for the compact rotation in donor().
Stress transform(Stress k, double angle) {
  double const c = std::cos(angle), s = std::sin(angle);
  double const q[3][3] = {{1, 0, 0}, {0, c, -s}, {0, s, c}};
  double const m[3][3] = {
      {k.xx, k.xy, k.xz}, {k.xy, k.yy, k.yz}, {k.xz, k.yz, k.zz}};
  double a[3][3]{};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int l = 0; l < 3; ++l)
        for (int r = 0; r < 3; ++r)
          a[i][j] += q[i][l] * m[l][r] * q[j][r];
  return {a[0][0], a[1][1], a[2][2], a[0][1], a[0][2], a[1][2]};
}
void setTensor(Case const& c, Layout const& plan, Flow& flow, Exchange ex,
               bool opposite) {
  auto sites = download(flow.nodes);
  Host<Stress> field(flow.tensors.size());
  for (int i = 0; i < int(plan.nodes.size()); ++i) {
    int j = sites[i].stress;
    if (j < 0)
      continue;
    auto const& n = plan.nodes[i];
    auto const x = ex.poseAt[n.side].world(n.position);
    field[j] =
        transform(manufactured(x, c.profile.radius, opposite ? n.side : 0),
                  -c.initial * n.side);
  }
  amrex::Gpu::copy(amrex::Gpu::hostToDevice, field.begin(), field.end(),
                   flow.tensors.begin());
}
void transferCheck(Case const& c, Layout const& plan, Flow& flow) {
  auto const ex =
      flow.exchange(c.initial, c.spin, Scatter::S2, Phase(c.phase), 1);
  setTensor(c, plan, flow, ex, true);
  flow.traces(ex);
  auto jets = workspace<TensorJet>(flow.jets.size());
  auto* out = jets.data();
  amrex::ParallelFor(int(jets.size()), [=] AMREX_GPU_DEVICE(int id) noexcept {
    out[id] = ex.donor(id / 2, id % 2);
  });
  auto got = download(jets);
  for (int side : {0, 1}) {
    auto const frame = ex.poseAt[side];
    long double square = 0, norm = 0;
    double peak = 0;
    long count = 0;
    for (int f = 0; f < int(plan.patches.size()); ++f) {
      auto const a = plan.patches[f];
      auto const& h = got[2 * f + side];
      for (int j = a.first; j < a.end; ++j) {
        auto b = plan.beams[j];
        for (int i = b.first; i < b.end; ++i) {
          auto e = plan.fragments[i];
          auto x = side ? shift(e.point, b.q) : e.point;
          auto d = delta(x, a.centre);
          auto v = transform(h.at(d.x, d.y, d.z), c.initial * side);
          auto exact = manufactured(frame.world(x), c.profile.radius, 1 - side);
          v.add(-1., exact);
          double error = magnitude(v), ref = magnitude(exact);
          double weight = e.volume * lbm3d::sliding::weight(b.q);
          square += weight * error * error;
          norm += weight * ref * ref;
          peak = std::max(peak, error);
          ++count;
        }
      }
    }
    AMREX_ALWAYS_ASSERT(count > 0 && norm > 0 && std::isfinite(square));
    std::cout << "PG_TENSOR " << side << " " << count << " "
              << std::sqrt(square / norm) << " " << peak << std::endl;
  }
}
// Verify the geometric null space and weighted momentum norm with
// independent test fields before using the table for a transport audit.
void checkFilter(Layout const& l, Flow const& flow) {
  if (flow.taps.empty())
    return;
  auto a = download(flow.taps);
  int const n = int(l.rows.size());
  Host<double> u(n), action(n);
  double moment = 0, before = 0, after = 0;
  auto site = [&](int i) { return l.nodes[l.rows[i].site]; };
  for (int i = 0; i < n; ++i) {
    u[i] = std::cos(4.132 * i);
    before += site(i).volume * u[i] * u[i];
  }
  for (int i = 0; i < n; ++i) {
    auto src = site(i);
    double r = 0, m[6]{};
    for (int q = 0; q < 19; ++q) {
      auto t = a[19 * i + q];
      int j = t.band;
      if (j < 0)
        continue;
      AMREX_ALWAYS_ASSERT(j < n &&
                          a[19 * j + lbm3d::d3q19::opposite[q]].band == i);
      auto dst = site(j);
      auto x = l.grid.centre(dst.index);
      auto y = l.grid.centre(src.index);
      auto d = delta(dst.position, src.position);
      r += t.weight * u[j];
      m[0] += t.weight;
      m[1] += t.weight * (x.y - y.y);
      m[2] += t.weight * (x.z - y.z);
      m[3] += t.weight * std::remainder(d.x, l.grid.nx);
      m[4] += t.weight * d.y;
      m[5] += t.weight * d.z;
    }
    for (double x : m)
      moment = std::max(moment, std::abs(x));
    for (int q = 0; q < 19; ++q) {
      auto t = a[19 * i + q];
      if (t.band >= 0)
        action[t.band] += t.weight * r;
    }
  }
  for (int i = 0; i < n; ++i) {
    double v = site(i).volume;
    double j = u[i] - flow.beta * action[i] / v;
    after += v * j * j;
  }
  AMREX_ALWAYS_ASSERT(moment < 1.e-12 && after < before && after > 0);
  std::cout << "PG_RESIDUAL " << moment << " " << after / before << std::endl;
}

// Compare compact half-range storage with a full D3Q19 vector.
// Construct the expected indices by an independent Cartesian rotation.
void verifyIncident() {
  using namespace lbm3d;
  double worst = 0;
  for (int parity : {0, 1}) {
    Incident packed{};
    double full[19]{};
    for (int q = 1; q < 19; ++q)
      if ((q % 2) == parity) {
        full[q] = q * q;
        packed.set(q, full[q]);
      }
    for (double turns :
         {-4., -2.25, -1., -.25, 0., .75, 1., 1.5, 2., 3.25, 4.}) {
      auto const rotation = DirectionMap::make(turns * Meridian::halfPi);
      for (int q = 1; q < 19; ++q) {
        Vec const c = displacement(q);
        auto sample = [&](double k) {
          double const a = k * Meridian::halfPi;
          int const y = int(std::round(std::cos(a) * c.y - std::sin(a) * c.z));
          int const z = int(std::round(std::sin(a) * c.y + std::cos(a) * c.z));
          for (int j = 1; j < 19; ++j)
            if (d3q19::cx[j] == c.x && d3q19::cy[j] == y && d3q19::cz[j] == z)
              return full[j];
          throw std::runtime_error("unmatched rotated velocity");
        };
        double const base = std::floor(turns), t = turns - base;
        auto const u = sample(base), v = sample(base + 1);
        double const w0 = u != 0 ? 1 - t : 0., w1 = v != 0 ? t : 0.;
        double const expected =
            w0 + w1 > 0 ? (w0 * u + w1 * v) / (w0 + w1) : 0.;
        worst = std::max(worst, std::abs(rotation.read(packed, q) - expected));
        double transferred = 0;
        for (int source = 1; source < 19; ++source)
          transferred +=
              remap::share(rotation, packed, q, source) * full[source];
        worst = std::max(worst, std::abs(transferred - expected));
      }
    }
  }
  // A spherical shell perturbation with no density, momentum or stress:
  // rest 12, axial -4, face diagonal 1. A rigidly rotated cylindrical
  // side must preserve the incident shell even at a grazing direction.
  double const pitch = 4 * Meridian::halfPi / 120;
  for (int k : {-15, -2, 0, 2, 15}) {
    double const theta = k * pitch;
    Vec const n{0., std::cos(.5 * pitch), std::sin(.5 * pitch)};
    Vec const native{0., std::cos(.5 * pitch - theta),
                     std::sin(.5 * pitch - theta)};
    Incident p{};
    auto const table = DirectionMap::make(theta);
    auto shell = [](Vec d) { return dot(d, d) == 1 ? -4. : 1.; };
    for (int q = 1; q < 19; ++q) {
      auto const d = displacement(q);
      if (dot(d, n) < 0)
        p.set(q, shell(d));
    }
    for (int q = 1; q < 19; ++q) {
      auto const d = displacement(q);
      if (dot(d, native) < 0)
        worst = std::max(worst, std::abs(table.read(p, q) - shell(d)));
    }
  }
  AMREX_ALWAYS_ASSERT(worst < 1.e-12);
  std::cout << "PG_INCIDENT " << sizeof(Incident) << " " << worst << std::endl;
}

// Host oracle for a small grid. Freeze the old AA contents, accumulate
// by source and by beam into separate destination populations, then
// reconstruct raw moments with the implicit half-force. No AA kernel,
// slot helper, destination adjacency list or production collision in this path.
void verifyAA(Case const& c, Layout const& l, Flow& flow) {
  using namespace lbm3d;
  using namespace lbm3d::sliding;
  checkFilter(l, flow);
  auto const sites = download(flow.nodes);
  Host<Stress> history(flow.tensors.size());
  auto const N = l.nodes.size();
  auto const grid = l.grid;
  constexpr auto opp = d3q19::opposite;
  constexpr auto cx = d3q19::cx, cy = d3q19::cy, cz = d3q19::cz;
  auto address = [&](int i, int q, bool odd) {
    auto const& n = l.nodes[i];
    int const dest = l.find(grid.move(n.index, q), n.side);
    return odd && dest >= 0 ? opp[q] * N + dest : q * N + i;
  };
  for (int t = 0; t < 4; ++t) {
    auto prior = download(flow.aa);
    auto state = download(flow.old);
    // Excite a fourth-order ghost. It has zero density, momentum and
    // stress at arrival, so a stress-only round trip cannot pass.
    int const centre = l.find(grid.cell(0, 0, 0), 1);
    AMREX_ALWAYS_ASSERT(centre >= 0 && l.nodes[centre].band < 0);
    for (int q = 0; q < 19; ++q) {
      int const source = l.find(grid.move(l.nodes[centre].index, opp[q]), 1);
      AMREX_ALWAYS_ASSERT(source >= 0 && l.nodes[source].band < 0);
      int const k = cz[q] ? 0 : (cx[q] ? 1 : -2) * (cy[q] ? 1 : -2);
      prior[address(source, q, t % 2)] += k * 1.e-5;
    }
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, prior.begin(), prior.end(),
                     flow.aa.begin());
    flow.advance(t, c.spin, Scatter::S2, Phase(c.phase), 1, c.initial);
    auto emitted = download(flow.aa);
    auto const cache = download(flow.tensors);
    double stressError = 0;
    auto actual = download(flow.old);
    auto const tickets = download(flow.raw);
    auto const slopes = download(flow.gradients);
    auto const gradients = download(flow.gradientK);
    Host<double> delta(19 * N);
    Host<unsigned char> seen(19 * N);
    Host<double> volume(19 * N);
    int missing = 0, mixed = 0;
    auto frame = [&](int side, int step) {
      return side ? pose(c.spin, c.initial + step * c.spin, true)
                  : pose(0, 0, true);
    };
    for (int i = 0; i < int(N); ++i) {
      auto n = l.nodes[i];
      auto r = grid.centre(n.index);
      auto p = frame(n.side, t);
      for (int q = 0; q < 19; ++q) {
        auto slot = address(i, q, t % 2);
        AMREX_ALWAYS_ASSERT(slot < prior.size() && !seen[slot]);
        seen[slot] = 1;
        int j = l.find(grid.move(n.index, q), n.side);
        if (j < 0) {
          ++missing;
          continue;
        }
        auto d = n.band < 0 ? Portion{1, {}} : l.direct[19 * n.band + q];
        double v = d.volume * prior[slot];
        if (n.band >= 0) {
          v += tangent(state[i], slopes[n.band].shift(d.offset), r, p, q);
          if (c.law.active()) {
            auto h = gradients[n.band];
            h.value = {};
            Stress s = h.at(d.offset.x, d.offset.y, d.offset.z);
            v += kinetic(s, native(state[i], r, p), q);
          }
        }
        delta[q * N + j] = v;
        volume[q * N + j] = d.volume;
        if (d.volume > 1.e-10 && d.volume < l.nodes[j].volume - 1.e-10)
          ++mixed;
      }
    }
    for (auto const& b : l.beams)
      for (int k = b.first; k < b.end; ++k) {
        auto const& e = l.fragments[k];
        delta[b.q * N + e.outer] += tickets[k].amount[0];
        delta[opp[b.q] * N + e.inner] += tickets[k].amount[1];
        volume[b.q * N + e.outer] += e.volume;
        volume[opp[b.q] * N + e.inner] += e.volume;
      }
    Host<State> predicted(N);
    Host<double> projected(flow.capped ? 19 * l.rows.size() : 0);
    double const mix = t ? flow.mix : 0;

    double err = 0, macro = 0;
    for (int i = 0; i < int(N); ++i) {
      auto const& n = l.nodes[i];
      auto const r = grid.centre(n.index);
      YZ pos{r.y, r.z};
      auto const p = frame(n.side, t + 1);
      auto const rest = native({}, r, p);
      auto minus = [&](lbm3d::Moments m, int q) {
        auto a = cx[q] * m.ux + cy[q] * m.uy + cz[q] * m.uz;
        return 2 * EquilibriumFromProjection(weight(q), a, m.rho, m.ux, m.uy,
                                             m.uz) -
               post(m, pos, p, q);
      };
      double f[19], rho = 0, x = 0, y = 0, z = 0;
      for (int q = 0; q < 19; ++q) {
        AMREX_ALWAYS_ASSERT(std::abs(volume[q * N + i] - n.volume) <
                            1.e-8 * n.volume);
        f[q] = minus(rest, q) + delta[q * N + i] / n.volume;
        rho += f[q];
        x += f[q] * cx[q];
        y += f[q] * cy[q];
        z += f[q] * cz[q];
      }
      auto yz = p.recover({y / rho, z / rho}, pos);
      auto w = p.toWorld(yz, pos);
      State a{rho - 1, x, rho * w.y, rho * w.z};
      lbm3d::Moments m{rho, x / rho, yz.y, yz.z};
      predicted[i] = a;
      auto fixed = native(actual[i], r, p);
      Stress b{};
      for (int q = 0; q < 19; ++q)
        receive(b, q, f[q] - minus(m, q));
      Stress measured{};
      auto tau = .5 * (c.law.tau + std::sqrt(c.law.tau * c.law.tau +
                                             18 * c.law.cs * c.law.cs *
                                                 magnitude(b) / rho));
      if (flow.capped && n.band >= 0) {
        Stress k{};
        k.add(1. - 1. / tau, b);
        int const h = sites[i].stress;
        Stress updated{};
        updated.add(mix, history[h]);
        updated.add(1. - mix, k);
        history[h] = updated;
        for (int q = 0; q < 19; ++q)
          projected[n.band * 19 + q] = k.population(q) + k.third(m, q);
        continue;
      }
      for (int q = 0; q < 19; ++q) {
        double const value = post(fixed, pos, p, q) - post(rest, pos, p, q) +
                             (1. - 1. / tau) * (f[q] - minus(m, q));
        auto saved = emitted[address(i, q, !(t % 2))];
        receive(measured, q,
                saved - post(fixed, pos, p, q) + post(rest, pos, p, q));
        double const d = std::abs(value - saved);
        AMREX_ALWAYS_ASSERT(d < 1.e-12);
        err = std::max(d, err);
      }
      int const k = sites[i].stress;
      if (c.law.active() && k >= 0) {
        Stress updated{};
        updated.add(1. - mix, measured);
        updated.add(mix, history[k]);
        history[k] = updated;
        updated.add(-1., cache[k]);
        double const e = magnitude(updated);
        AMREX_ALWAYS_ASSERT(e < 1.e-12);
        stressError = std::max(stressError, e);
      }
    }
    if (!flow.taps.empty()) {
      // Independent host scatter of the residual transpose. The GPU
      // gathers across reverse links into disjoint destinations.
      auto taps = download(flow.taps);
      for (int sweep = 0; sweep < (flow.capped ? 4 : 1); ++sweep) {
        Host<Stress> changes(flow.capped ? l.rows.size() : 0);
        auto base = predicted;
        for (int i = 0; i < int(l.rows.size()); ++i) {
          State r{};
          Stress residual{};
          for (int q = 0; q < 19; ++q) {
            auto a = taps[19 * i + q];
            if (a.band >= 0) {
              auto j = l.rows[a.band].site;
              r = r + base[j] * a.weight;
              if (flow.capped)
                residual.add(a.weight, history[sites[j].stress]);
            }
          }
          r.r = 0;
          double taper = 1.;
          if (sweep >= 2) {
            auto p = grid.centre(l.nodes[l.rows[i].site].index);
            double dx = c.shape == 5
                            ? std::abs(p.x + c.profile.radius)
                            : std::abs(std::abs(p.x) - c.profile.radius);
            taper = std::clamp((4. - dx) * .5, 0., 1.);
          }
          for (int q = 0; q < 19; ++q) {
            auto a = taps[19 * i + q];
            if (a.band < 0)
              continue;
            int j = l.rows[a.band].site;
            double const gain =
                taper * flow.beta * a.weight / l.nodes[j].volume;
            predicted[j] = predicted[j] - r * gain;
            if (flow.capped)
              changes[a.band].add(-gain, residual);
          }
        }
        for (int i = 0; i < int(changes.size()); ++i) {
          int const j = l.rows[i].site;
          auto const n = l.nodes[j];
          auto const p = frame(n.side, t + 1);
          auto const x = grid.centre(n.index);
          auto m = native(predicted[j], x, p);
          auto const d = changes[i];
          history[sites[j].stress].add(1. - mix, d);
          for (int q = 0; q < 19; ++q)
            projected[i * 19 + q] += d.population(q) + d.third(m, q);
        }
      }
      if (flow.capped)
        for (auto const& row : l.rows) {
          auto i = row.site;
          auto const n = l.nodes[i];
          auto p = frame(n.side, t + 1);
          auto x = grid.centre(n.index);
          Stress e = history[sites[i].stress];
          e.add(-1., cache[sites[i].stress]);
          AMREX_ALWAYS_ASSERT(magnitude(e) < 1.e-12);
          stressError = std::max(stressError, magnitude(e));
          for (int q = 0; q < 19; ++q) {
            auto value =
                population(predicted[i], x, p, q) + projected[19 * n.band + q];
            double d = std::abs(value - emitted[address(i, q, !(t % 2))]);
            AMREX_ALWAYS_ASSERT(d < 1.e-12);
            err = std::max(err, d);
          }
        }
    }
    if (c.law.active())
      std::cout << "PG_HISTORY " << t + 1 << " " << stressError << std::endl;
    for (int i = 0; i < int(N); ++i) {
      double const diff = (predicted[i] - actual[i]).norm();
      AMREX_ALWAYS_ASSERT(diff < 1.e-12);
      macro = std::max(macro, diff);
    }
    AMREX_ALWAYS_ASSERT(mixed > 0 && missing > 0 &&
                        flow.failure.dataValue() == 0);
    std::cout << "PG_AA " << t + 1 << " " << 19 * N << " " << missing << " "
              << mixed << " " << macro << " " << err << std::endl;
  }
}
// A continuous tensor isolates redistribution by the five-moment solve.
// Start from lab rest, so the entire deviation in each realised ticket
// is attributable to the prescribed stress. No analytic data in flow runs.
void packetCheck(Case const& c, Layout const& plan, Flow& flow,
                 remap::Pgram3D* remapping) {
  auto const ex =
      flow.exchange(c.initial, c.spin, Scatter::S2, Phase(c.phase), 1);
  setTensor(c, plan, flow, ex, false);
  auto* state = flow.old.data();
  amrex::ParallelFor(
      int(flow.old.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
        state[i] = {};
        if (ex.outgoing) {
          auto n = ex.nodes[i];
          auto r = ex.grid.centre(n.index);
          auto m = native({}, r, ex.poseAt[n.side].before);
          for (int q = 0; q < 19; ++q)
            ex.outgoing[amrex::Long(q) * ex.count + i] =
                n.stress < 0 ? 0. : kinetic(ex.postK[n.stress], m, q);
        }
      });
  if (remapping)
    remapping->advance(flow, 0, c.spin, c.initial);
  else
    flow.advance(0, c.spin, Scatter::S2, Phase(c.phase), 1, c.initial);
  auto got = download(flow.raw);
  AMREX_ALWAYS_ASSERT(flow.failure.dataValue() == 0 &&
                      flow.worst.dataValue() < 1.e-12 &&
                      flow.readback.dataValue() < 1.e-12);
  for (int side : {0, 1}) {
    auto frame = ex.poseAt[side];
    long double square = 0, norm = 0;
    for (auto const& b : plan.beams) {
      int const q = side ? lbm3d::d3q19::opposite[b.q] : b.q;
      for (int i = b.first; i < b.end; ++i) {
        auto const& e = plan.fragments[i];
        auto const x = side ? shift(e.point, b.q) : e.point;
        auto const& n = plan.nodes[side ? e.inner : e.outer];
        auto const src =
            shift(plan.grid.centre(n.index), lbm3d::d3q19::opposite[q]);
        auto const t =
            transform(manufactured(frame.world(x), c.profile.radius, 0),
                      -c.initial * side);
        double const expected = kinetic(t, native({}, src, frame.before), q);
        double const error = got[i].amount[side] / e.volume - expected;
        double const w = e.volume / lbm3d::sliding::weight(q);
        square += w * error * error;
        norm += w * expected * expected;
      }
    }
    AMREX_ALWAYS_ASSERT(norm > 0 && std::isfinite(square));
    std::cout << "PG_PACKET " << side << " " << std::sqrt(square / norm) << " "
              << flow.worst.dataValue() << " " << flow.readback.dataValue()
              << std::endl;
  }
}
// A closed wall also has zero net mass flow. Verify signed flow and its
// magnitude on each moving panel, starting from the streamed amounts.
void throughFlow(Case const& c, Layout const& plan, Flow const& flow) {
  auto const phase = Phase(c.phase);
  Host<Span> spans;
  for (auto const& ring : plan.rings)
    spans.emplace_back(ring.count, phase, c.initial, c.spin);
  State const u = c.exact({}, 0);
  auto const raw = download(flow.raw);
  auto const applied = download(flow.applied);
  auto const through = download(flow.through);
  for (int side = 0; side < 2; ++side) {
    double pos = 0, neg = 0, analytic = 0, peak = 0, delta = 0;
    auto const p = pose(side ? c.spin : 0, side ? c.initial : 0, true);
    auto const v = p.inverse({u.y, u.z});
    for (int f = 0; f < int(plan.patches.size()); ++f) {
      auto const& a = plan.patches[f];
      double flux = 0;
      for (int j = a.first; j < a.end; ++j) {
        auto const& b = plan.beams[j];
        int const q = side ? b.q : lbm3d::d3q19::opposite[b.q];
        for (int k = b.first; k < b.end; ++k) {
          auto const& h = plan.fragments[k];
          auto const& n = plan.nodes[side ? h.inner : h.outer];
          flux += h.volume * population(u, plan.grid.centre(n.index), p, q) -
                  raw[k].amount[side];
        }
      }
      for (int k = plan.starts[f]; k < plan.starts[f + 1]; ++k) {
        int const t = plan.incidents[k];
        flux += (t > 0 ? 1 : -1) * through[2 * (std::abs(t) - 1) + side].a[0];
      }
      if (side) {
        auto m = [&](Response const& r) {
          return r.evaluate(0, {u.x, v.y, v.z}).m;
        };
        auto ring = plan.rings[a.ring];
        int const previous = f == ring.first ? f + ring.count - 1 : f - 1;
        flux += m(plan.angularMetrics[previous]) - m(plan.angularMetrics[f]);
        for (int g : {a.previous, a.next}) {
          int other = plan.patches[g].ring;
          if (other == a.ring)
            continue;
          int parts = std::max(1, plan.rings[other].count / ring.count);
          flux += g == a.previous ? parts * m(plan.axialMetrics[other])
                                  : -parts * m(plan.axialMetrics[a.ring]);
        }
      }
      double report = 0;
      auto const& span = spans[a.ring];
      for (int t = 0; t < 3; ++t)
        if (span.part(t))
          report += span.part(t) * applied[3 * (2 * f + side) + t].a[0];
      double const area = std::sqrt(dot(a.area, a.area));
      delta = std::max(delta, std::abs(flux - report) / area);
      auto expected = [&](double t) {
        double const angle = side ? c.initial + c.spin * t : 0.;
        auto const n = pose(0, angle, true).rotate({a.area.y, a.area.z});
        return (side ? 1 : -1) * (a.area.x * u.x + n.y * u.y + n.z * u.z);
      };
      double const exact =
          phase == Phase::Start ? expected(0)
          : phase == Phase::Midpoint
              ? expected(.5)
              : (expected(0) + 4 * expected(.5) + expected(1)) / 6;
      analytic += std::max(0., exact);
      pos += std::max(0., flux);
      neg += std::max(0., -flux);
      peak = std::max(peak, std::abs(flux - exact) / area);
    }
    std::cout << "PG_CROSS " << side << ' ' << pos << ' ' << neg << ' '
              << analytic << ' ' << peak << ' ' << delta << std::endl;
    AMREX_ALWAYS_ASSERT(analytic > 0 && std::abs(pos / analytic - 1) < 1.e-6 &&
                        std::abs(neg / analytic - 1) < 1.e-6 && peak < 1.e-6 &&
                        delta < 1.e-12);
  }
}

// The Jacobian is needed even when the volume is tiny. Check its action
// independently on a mixed perturbation, with density, momentum and spin.
void checkTangent() {
  State const v{.02, .013, -.028, .007}, d{-.015, .021, .033, -.037};
  Vec const x{-.5, 10.5, -6.5};
  double worst = 0;
  for (double omega : {-.001, 0., .001})
    for (int q = 0; q < 19; ++q) {
      auto p = pose(omega, -.57, true);
      auto diff = [&](double h) {
        return (population(v + d * h, x, p, q) -
                population(v - d * h, x, p, q)) /
               (2 * h);
      };
      double const reference = (4 * diff(.005) - diff(.01)) / 3;
      worst = std::max(worst, std::abs(tangent(v, d, x, p, q) - reference));
    }
  std::cout << "PG_TANGENT " << worst << std::endl;
  AMREX_ALWAYS_ASSERT(worst < 1.e-12);
}

template <class... V> std::size_t bytes(V const&... vectors) {
  return ((vectors.capacity() * sizeof(typename V::value_type)) + ...);
}

// Only the host sites and the audit buffer are needed after the
// optional first-step signed-flux check.
template <class... V> void releaseTables(V&... vectors) {
  std::cout << "PG_HOST_RELEASE " << bytes(vectors...) << std::endl;
  (V{}.swap(vectors), ...);
}

// Fixed laboratory ports. The axial middle station is inside the rotor.
// Only the sampled scalars cross the device boundary at a sampling time.
void acoustic(Case const& c, Flow const& flow, int t, PortBuffer& sample) {
  if (c.wave || c.sphere)
    return pressurePorts(flow, t, sample, c.factor);
  auto const grid = c.grid;
  auto const* state = flow.old.data();
  auto const* index = flow.lookup.data();
  auto* out = sample.dataPtr();
  bool const paired = c.paired;
  auto const p = pose(c.spin, c.spin * t, true);
  amrex::ParallelFor(6, [=] AMREX_GPU_DEVICE(int a) noexcept {
    int const station = a % 3, x = station == 0 ? -32 : station == 1 ? -4 : 32;
    bool const rotor = paired && station == 1;
    lbm3d::sliding::YZ r{a < 3 ? 0. : 9., 0.};
    if (rotor)
      r = p.inverse(r);
    int const y = int(std::floor(r.y - .5)), z = int(std::floor(r.z - .5));
    double rho = 0, ux = 0;
    for (int i = x - 1; i <= x; ++i)
      for (int j = y; j <= y + 1; ++j)
        for (int k = z; k <= z + 1; ++k) {
          double const w =
              .5 * (1 - std::abs(j + .5 - r.y)) * (1 - std::abs(k + .5 - r.z));
          auto const u = state[index[grid.cell(i, j, k) + rotor * grid.size()]];
          rho += w * (1 + u.r);
          ux += w * u.x / (1 + u.r);
        }
    (*out)[2 * a] = rho;
    (*out)[2 * a + 1] = ux;
  });
  auto data = sample.dataValue();
  std::cout << "PG_AXIAL " << t;
  for (int i = 0; i < 12; ++i) {
    AMREX_ALWAYS_ASSERT(std::isfinite(data[i]));
    std::cout << ' ' << data[i];
  }
  std::cout << '\n';
}

// Volume belongs to the physical source, not to the storage slot on odd
// AA steps. This squared norm includes the bulk and all kinetic modes.
// It is a perturbation diagnostic in native lattice units, not sound power.
void populationNorm(Flow& flow, Case const& c, int step) {
  if (flow.aa.empty())
    return;
  auto const ex = flow.exchange(c.initial + step * c.spin, c.spin,
                                Scatter(c.scatter), Phase(c.phase), c.trace);
  amrex::ReduceOps<amrex::ReduceOpSum> op;
  amrex::ReduceData<double> data(op);
  using Tuple = typename decltype(data)::Type;
  op.eval(ex.count, data, [=] AMREX_GPU_DEVICE(int i) noexcept -> Tuple {
    int const band = ex.nodes[i].band;
    double const volume = band < 0 ? 1. : ex.cuts[band].volume;
    double sum = 0.;
    for (int q = 0; q < 19; ++q) {
      double const v = ex.outgoing[ex.slot(i, q, step % 2)];
      sum += v * v / lbm3d::sliding::weight(q);
    }
    return {volume * sum};
  });
  double const norm = amrex::get<0>(data.value());
  AMREX_ALWAYS_ASSERT(std::isfinite(norm) && norm >= 0.);
  std::cout << "PG_POP_NORM2 " << step << " " << norm << std::endl;
}

// Diagnostic only. A small deterministic velocity disturbance excites
// unresolved modes without modifying the ordinary uniform-flow test.
void diagnose(Flow const& flow, Layout const& l, Host<State> const& state,
              int t) {
  double peak = 0;
  int where = -1;
  static Host<State> previous;
  long double sum = 0, lag = 0, energy = 0, jump = 0;
  for (int i = 0; i < int(state.size()); ++i) {
    auto const& n = l.nodes[i];
    if (n.band < 0)
      continue;
    auto u = state[i];
    auto dotv = [](State a, State b) {
      return a.x * b.x + a.y * b.y + a.z * b.z;
    };
    if (double speed = std::sqrt(dotv(u, u)); speed > peak) {
      peak = speed;
      where = i;
    }
    sum += n.volume * dotv(u, u);
    if (previous.size() == state.size()) {
      lag += n.volume * dotv(u, previous[i]);
      energy += n.volume * dotv(previous[i], previous[i]);
    }
    for (int q = 1; q < 7; ++q) {
      int j = l.lookup[n.side * l.grid.size() + l.grid.move(n.index, q)];
      if (j >= 0) {
        auto d = state[j] - u;
        jump += n.volume * dotv(d, d) / 6;
      }
    }
  }
  if (where >= 0 && sum > 0 && !flow.tensors.empty()) {
    auto k = download(flow.tensors);
    auto sites = download(flow.nodes);
    double ss = 0, jj = 0, lr = 0, power = 0;
    auto top = l.nodes[where];
    for (int i = 0; i < int(state.size()); ++i) {
      auto n = l.nodes[i];
      auto d = delta(l.grid.centre(n.index), l.grid.centre(top.index));
      if (n.side != top.side || d.x * d.x + d.y * d.y + d.z * d.z > 36)
        continue;
      if (sites[i].stress < 0)
        continue;
      double b = magnitude(k[sites[i].stress]);
      ss += n.volume * b * b;
      auto a = state[i];
      jj += n.volume * (a.x * a.x + a.y * a.y + a.z * a.z);
      constexpr auto cx = lbm3d::d3q19::cx, cy = lbm3d::d3q19::cy,
                     cz = lbm3d::d3q19::cz;
      for (int q = 1; q < 7; ++q) {
        int j = l.find(l.grid.move(n.index, q), n.side);
        if (j < 0)
          continue;
        auto u = state[j];
        auto v = cx[q] * a.x + cy[q] * a.y + cz[q] * a.z;
        auto w = cx[q] * u.x + cy[q] * u.y + cz[q] * u.z;
        auto weight = std::min(n.volume, l.nodes[j].volume);
        lr += weight * v * w;
        power += weight * (v * v + w * w) * .5;
      }
    }
    std::cout << "PG_LOCAL " << t << " " << std::sqrt(ss / jj) << " "
              << lr / power << std::endl;
  }
  previous = state;
  if (where >= 0 && sum > 0) {
    auto n = l.nodes[where];
    auto r = l.grid.centre(n.index);
    std::cout << "PG_MODE " << t << " " << where << " " << n.side << " " << r.x
              << " " << r.y << " " << r.z << " " << n.volume << " " << peak
              << " " << std::sqrt(sum) << " "
              << (energy > 0 ? lag / std::sqrt(energy * sum) : 0) << " "
              << std::sqrt(jump / sum) << std::endl;
  }
}
// For j=(0,U,G*y) the U*G term of jj/rho at unit density
// must induce exactly the same ridge torque as K_yz=U*G*y.
// The next trace and ridge launches overwrite all scratch used here.
void checkRidgeFlux(Flow& flow) {
  auto ex =
      flow.exchange(Meridian::halfPi / 20, 0., Scatter::S2, Phase::Midpoint, 1);
  Host<double> diff(flow.torque.size(), 0.);
  constexpr double U = .03, G = .0007;
  for (int run = 0; run < 5; ++run) {
    bool const pure = run == 4;
    double const u = run % 2 ? U : -U, g = run & 2 ? G : -G;
    amrex::ParallelFor(
        int(flow.jets.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
          double const y = ex.poseAt[i % 2].world(ex.patches[i / 2].centre).y;
          Jet j{};
          TensorJet t{};
          if (pure) {
            t.value.yz = U * G * y;
            t.dy.yz = U * G;
          } else {
            j.value = {0, 0, u, g * y};
            j.derivative.y.z = g;
          }
          ex.jets[i] = j;
          ex.faceK[i] = t;
        });
    amrex::ParallelFor(int(flow.torque.size()),
                       [=] AMREX_GPU_DEVICE(int i) noexcept { ex.ridge(i); });
    auto const torque = download(flow.torque);
    for (std::size_t i = 0; i < diff.size(); ++i)
      diff[i] += (pure ? -1. : .25 * u * g / (U * G)) * torque[i];
  }
  AMREX_ALWAYS_ASSERT(!diff.empty());
  for (double d : diff)
    AMREX_ALWAYS_ASSERT(std::abs(d) < 1.e-14);
}

// Opposite constant stresses must cancel on every arc, even when
// the panel and the overlapping piece have different angular moments.
// The mass split still contains the affine momentum increment.
void checkSplitStress(Flow& flow, bool cylinder) {
  auto const ex = flow.exchange(2 * Meridian::halfPi / flow.sectors, 0.,
                                Scatter::S2, Phase::Midpoint, 1);
  int const count = int(flow.jets.size());
  for (int mode = 0; mode < (cylinder ? 3 : 2); ++mode) {
    amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(int id) noexcept {
      Jet j{};
      TensorJet k{};
      if (mode == 0) {
        j.derivative.y.z = 6.e-4;
        k.value.yz = 1.e-4;
      } else if (mode == 2) {
        // Opposite half ranges supply the two terms of a zero traction.
        if (id % 2)
          k.value.yz = 1.e-4;
        else
          j.derivative.y.z = 6.e-4;
      } else {
        j.derivative.y.y = 3.e-4;
        j.derivative.z.z = -3.e-4;
        k.value.yy = 1.e-4;
        k.value.zz = -1.e-4;
      }
      ex.jets[id] = j;
      ex.faceK[id] = k;
      ex.incident[id] = {};
    });
    amrex::ParallelFor(count, [=] AMREX_GPU_DEVICE(int id) noexcept {
      for (int slot = 0; slot < 3; ++slot) {
        System sys{};
        if (ex.span.part(slot))
          ex.splitFlux(sys, id, slot);
        ex.applied[3 * id + slot] = sys.flux;
      }
    });
    for (auto const& flux : download(flow.applied))
      for (int j = 1; j < 5; ++j)
        AMREX_ALWAYS_ASSERT(std::abs(flux.a[j]) < 1.e-14);
  }
}

// With j_x alternating across axial layers and an affine envelope A,
// the post-collision K_xt is (1-tau)*d_t(j_x)/3. The half-step traction
// is therefore (0.5-tau)*d_t(j_x)/3. Excite just one side so averaging
// the two opposite signs cannot hide an incorrect reconstruction.
// This check consumes the fixture state and must run after the AA check.
void checkDiskTraction(Flow& flow, Layout const& plan) {
  auto const ex = flow.exchange(2 * Meridian::halfPi / flow.sectors, 0.,
                                Scatter::S2, Phase::Midpoint, 1);
  constexpr double y = .003, z = -.004, tau = .500144;
  auto* state = flow.old.data();
  auto* stress = flow.tensors.data();
  double const tangent = std::tan(Meridian::halfPi / flow.sectors);
  for (int source : {0, 1}) {
    amrex::ParallelFor(ex.count, [=] AMREX_GPU_DEVICE(int i) noexcept {
      auto n = ex.nodes[i];
      Vec const x = ex.grid.centre(n.index);
      auto const p = ex.poseAt[n.side].before;
      Vec const r = ex.poseAt[n.side].world(x);
      double const sign = n.side != source             ? 0.
                          : (int(std::floor(x.x)) & 1) ? -1.
                                                       : 1.;
      state[i] = {0, sign * (.02 + y * r.y + z * r.z), 0, 0};
      if (n.stress >= 0) {
        auto const d = p.inverse({y, z});
        double const k = sign * (1 - tau) / 3;
        stress[n.stress] = {0, 0, 0, k * d.y, k * d.z, 0};
      }
      ex.beginAA(i);
    });
    flow.traces(ex);
    amrex::ParallelFor(int(flow.jets.size()),
                       [=] AMREX_GPU_DEVICE(int id) noexcept {
                         auto const patch = ex.patches[id / 2];
                         if (!patch.area.x)
                           return;
                         for (int q = 3; q <= 6; ++q)
                           AMREX_ALWAYS_ASSERT(!ex.incident[id].has(q) &&
                                               ex.incident[id].get(q) == 0.);
                         for (int slot = 0; slot < 2; ++slot) {
                           System sys{};
                           ex.splitFlux(sys, id, slot);
                           ex.applied[3 * id + slot] = sys.flux;
                         }
                       });
    auto const flux = download(flow.applied);
    double largest = 0;
    for (int id = 0; id < int(flow.jets.size()); ++id) {
      auto const& a = plan.patches[id / 2];
      auto const r = ex.poseAt[id % 2].world(a.centre);
      if (!a.area.x || std::hypot(r.y, r.z) > plan.profile.radius - 4.)
        continue;
      double const x =
          a.centre.x + (source ? -.5 : .5) * (a.area.x > 0 ? 1. : -1.);
      double const sign = (int(std::floor(x)) & 1) ? -1. : 1.;
      for (int slot = 0; slot < 2; ++slot) {
        // At exactly half a sector the arc lever is perpendicular to
        // the panel radius. The receiver orientation cancels its sign.
        double const lever = (slot ? -1. : 1.) * tangent * (r.y * y + r.z * z);
        double const exact = .5 * sign * a.area.x * (.5 - tau) / 3 * lever;
        auto const& v = flux[3 * id + slot].a;
        double const moment = v[4] - (r.y * v[3] - r.z * v[2]);
        AMREX_ALWAYS_ASSERT(std::abs(moment - exact) < 1.e-14);
        largest = std::max(largest, std::abs(exact));
      }
    }
    AMREX_ALWAYS_ASSERT(largest > 1.e-10);
  }
}

void run() {
  Case c;
  std::cout << std::setprecision(17) << "PG_CASE " << c.scale << ' ' << c.shape
            << ' ' << c.scatter << ' ' << c.phase << ' ' << c.paired << ' '
            << c.spin << std::endl;
  using clock = std::chrono::steady_clock;
  std::cout << "PG_INPUT " << c.uniform << ' ' << c.trace << ' ' << c.initial
            << std::endl;
  std::cout << "PG_PROJECTION pair5" << std::endl;
  checkTangent();
  auto begin = clock::now();
  int const pitch =
      (c.stability || c.pulse || c.sphere) ? 10 * c.wallRadius : 80 * c.scale;
  std::cout << "PG_GRID " << c.grid.nx << ' ' << c.grid.ny << ' ' << c.grid.nz
            << ' ' << c.profile.radius << ' ' << pitch << std::endl;
  int bgk = 0;
  amrex::ParmParse pp("pg");
  pp.query("bgk", bgk);
  int const incident = c.incident;
  if (incident) {
    AMREX_ALWAYS_ASSERT(incident == 1 && bgk == 1 && c.paired &&
                        c.law.active());
    std::cout << "PG_STUDY surfel_incident_volume" << std::endl;
  }
  AMREX_ALWAYS_ASSERT(!pp.contains("mix") && !pp.contains("beta") &&
                      !pp.contains("pole") && !pp.contains("gain") &&
                      !pp.contains("split"));
  int const pole = !bgk || !c.paired                ? 1
                   : c.profile.smooth()             ? 2
                   : c.shape == 5 && c.law.active() ? 3
                                                    : 1;
  bool const pgram3D = remap::usePgram3D(pp);
  AMREX_ALWAYS_ASSERT(!pgram3D || incident);
  Layout plan(c.grid, c.profile, pitch, c.paired, c.spin, Phase(c.phase), pole,
              incident ? SlopeFit::Volume : SlopeFit::Anchored, pgram3D);

  std::cout << "PG_CLOSURE " << plan.closure << ' ' << plan.momentClosure << ' '
            << plan.scaledClosure << std::endl;
  std::cout << "PG_DIRECT " << plan.rawScaled << ' ' << plan.negative
            << std::endl;
  AMREX_ALWAYS_ASSERT(plan.scaledClosure < 1.e-8 && plan.negative < 1.e-8);
  std::cout << "PG_TRANSIT " << plan.chords.size() << ' ' << plan.transitVolume
            << std::endl;
  std::cout << "PG_LAYOUT " << plan.nodes.size() << ' ' << plan.rows.size()
            << ' ' << plan.patches.size() << ' ' << plan.fragments.size() << ' '
            << plan.minVolume << ' ' << plan.closure << ' '
            << std::chrono::duration<double>(clock::now() - begin).count()
            << std::endl;
  Host<State> data;
  data.reserve(plan.nodes.size());
  Frame const start{pose(c.spin, c.initial, true), {}};
  for (auto const& n : plan.nodes)
    data.push_back(c.exact(n.side ? start.world(n.position) : n.position, 0));
  int disturb = 0, contract = 0;
  pp.query("disturb", disturb);
  pp.query("contract", contract);
  AMREX_ALWAYS_ASSERT(!pp.contains("smooth") && (disturb == 0 || disturb == 1));
  if (disturb) {
    AMREX_ALWAYS_ASSERT(c.uniform == 1 && c.paired);
    unsigned seed = 9773;
    auto noise = [&]() {
      seed = 1664525u * seed + 1013904223u;
      return 1.e-9 * (double(seed) / 2147483648. - 1.);
    };
    for (auto& u : data)
      u = {noise(), noise(), noise(), noise()};
    std::cout << "PG_DISTURB " << disturb << std::endl;
  }
  Flow flow(plan, data, c.law, bgk);
  SphereWall wall;
  if (c.sphere) {
    AMREX_ALWAYS_ASSERT(bgk && !contract && !disturb);
    wall.install(flow, plan, c.wallRadius, c.angular, c.speed, c.torque != 0);
  }
  if (bgk) {
    AMREX_ALWAYS_ASSERT(bgk == 1 && c.trace && c.scatter == 2);
    flow.enableAA(plan, incident != 0);
    if (incident)
      AMREX_ALWAYS_ASSERT(!flow.incident.empty() && flow.mix == 0 &&
                          flow.beta == 0 && flow.taps.empty() && !flow.capped);
    std::cout << "PG_COUPLING " << pole << " " << flow.mix << " " << flow.beta
              << std::endl;
    auto ex = flow.exchange(c.initial, c.spin, Scatter::S2, Phase(c.phase), 1);
    amrex::ParallelFor(int(plan.nodes.size()),
                       [=] AMREX_GPU_DEVICE(int i) noexcept { ex.beginAA(i); });
    std::cout << "PG_BGK " << bytes(flow.aa) << std::endl;
  }
  std::unique_ptr<remap::Pgram3D> remapping;
  if (pgram3D) {
    AMREX_ALWAYS_ASSERT(incident && !contract && !c.sphere &&
                        Phase(c.phase) == Phase::Midpoint);
    remapping = std::make_unique<remap::Pgram3D>(plan);
    verifyIncident();
  }
  if (contract) {
    AMREX_ALWAYS_ASSERT(contract == 1 && bgk && c.paired && !c.pulse &&
                        !c.uniform && !disturb && c.scale == 1);
    if (incident) {
      verifyIncident();
      checkRidgeFlux(flow);
      checkSplitStress(flow, c.shape == 2);
    }
    verifyAA(c, plan, flow);
    if (incident && c.shape == 2)
      checkDiskTraction(flow, plan);
    return;
  }
  std::cout << "PG_RELAX " << c.law.tau << " " << c.law.cs << " "
            << bytes(flow.tensors, flow.buffer, flow.faceK, flow.gradientK,
                     flow.lever)
            << std::endl;
  std::cout << "PG_BYTES " << bytes(plan.nodes, data) << ' '
            << bytes(flow.incident, flow.taps, flow.high, wall.links,
                     wall.loads, wall.shell.links, wall.shell.flux, flow.aa,
                     flow.nodes, flow.cuts, flow.lookup, flow.rows,
                     flow.stencil, flow.entries, flow.fragments, flow.beams,
                     flow.patches, flow.direct, flow.gradients, flow.jets,
                     flow.raw, flow.systems, flow.correction, flow.applied,
                     flow.chords, flow.starts, flow.incidents, flow.through,
                     flow.rings, flow.phases, flow.ridges, flow.torque,
                     flow.angularMetrics, flow.axialMetrics, flow.old,
                     flow.next, flow.tensors, flow.buffer, flow.faceK,
                     flow.gradientK, flow.lever)
            << ' ' << bytes(flow.angularMetrics, flow.axialMetrics)
            << std::endl;
  if (c.law.active())
    collisionCheck();
  if (c.tensor) {
    transferCheck(c, plan, flow);
    packetCheck(c, plan, flow, remapping.get());
    if (remapping)
      remapping->report();
    std::cout << "PG_TENSOR_COMPLETE " << c.scale << std::endl;
    return;
  }
  auto const init = measure(c, plan, flow, 0, {}, data, wall);
  if (disturb)
    populationNorm(flow, c, 0);
  amrex::Gpu::DeviceScalar<amrex::GpuArray<double, 12>> ports(
      amrex::GpuArray<double, 12>{});
  if (c.sphere)
    acoustic(c, flow, 0, ports);
  if (c.pulse) {
    std::cout << "PG_PULSE " << c.pulse << '\n';
    if (c.spot)
      std::cout << "PG_SPOT 6 6" << '\n';
    if (c.wave)
      std::cout << "PG_WAVE " << c.wave << '\n';
    acoustic(c, flow, 0, ports);
  }
  auto const started = clock::now();
  for (int t = 0; t < c.steps; ++t) {
    if (c.sphere)
      wall.prepare(flow, t, c.spin, c.angular, Phase(c.phase));
    if (remapping)
      remapping->advance(flow, t, c.spin, c.initial);
    else
      flow.advance(t, c.spin, Scatter(c.scatter), Phase(c.phase), c.trace,
                   c.initial);
    if (c.pulse || c.sphere)
      acoustic(c, flow, t + 1, ports);
    if (t == 0 && c.paired && c.uniform == 2 && c.trace && c.scatter == 2)
      throughFlow(c, plan, flow);
    if (t == 0 && !disturb)
      releaseTables(plan.lookup);
    if (t == 0)
      releaseTables(plan.rows, plan.stencil, plan.entries, plan.fragments,
                    plan.beams, plan.patches, plan.direct, plan.chords,
                    plan.starts, plan.incidents, plan.ridges,
                    plan.angularMetrics, plan.axialMetrics);
    if ((c.sphere &&
         ((t + 1) % int(std::round(512 * c.factor * c.factor)) == 0 ||
          (c.torque && t + 1 == int(std::round(32 * c.factor * c.factor))))) ||
        (c.uniform && (t + 1) % 512 <= 1) || t + 1 == 96 * c.scale * c.scale ||
        t + 1 == c.steps) {
      measure(c, plan, flow, t + 1, init, data, wall);
      if (disturb) {
        populationNorm(flow, c, t + 1);
        diagnose(flow, plan, data, t + 1);
      }
    }
  }
  if (c.law.active()) {
    auto range = flow.limits.dataValue();
    AMREX_ALWAYS_ASSERT(range[0] >= c.law.tau && range[0] <= range[1] &&
                        std::isfinite(range[1]));
    std::cout << "PG_TAU " << range[0] << " " << range[1] << std::endl;
  }
  if (remapping)
    remapping->report();
  std::cout << "PG_SECONDS "
            << std::chrono::duration<double>(clock::now() - started).count()
            << std::endl;
  std::cout << "PG_COMPLETE " << c.steps << std::endl;
}
} // namespace
int main(int argc, char** argv) {
  amrex::Initialize(argc, argv);
  AMREX_ALWAYS_ASSERT(amrex::ParallelDescriptor::NProcs() == 1);
  run();
  amrex::Finalize();
}
