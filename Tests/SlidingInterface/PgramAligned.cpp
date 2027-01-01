// PG04-06. Local collision, half-space constraints, scatter and the
// zero-speed same-grid limit in actual AA storage. No rotating geometry.
#include "PgramCollision.H"
#include "PgramGeometry.H"
#include <InitialStateWriter.H>
#include <MultiRegionDriver.H>
#include <PhysicalPopulations.H>
#include <PopulationStepCorrection.H>
#include <AMReX.H>
#include <AMReX_ParReduce.H>
#include <AMReX_Print.H>
#include <cmath>

namespace {
using namespace amrex;
using namespace lbm3d;
namespace pg = lbm3d::sliding::pgram;

void checkCollision() {
  // The same xy Hermite perturbation on both sides changes shear but has
  // zero density and momentum on the full stencil. Swapping each opposed
  // incoming pair transmits that perturbation. The raw collision loses it.
  constexpr double shear = .0002, ux = .03;
  double inA = 0, inB = 0, toA = 0, toB = 0, rawXY = 0, xy = 0;
  for (int q : d3q19::outgoing_face_directions[1]) {
    double const w =
        double(d3q19::weight_numerators[q]) / d3q19::weight_denominator;
    double const plus = Equilibrium(w, 1, 0, 0, 1, ux, 0, 0);
    double const minus = Equilibrium(w, -1, 0, 0, 1, ux, 0, 0);
    int const y = d3q19::cy[q];
    double const a = plus + y * shear, b = minus + y * shear;
    auto const raw = pg::initialOutgoing(a, b, plus + minus);
    auto const out = pg::transparentAligned(a, b, plus + minus);
    // Pair correction cancels evenEq. Check the raw output independently
    // with unequal densities, tangential speeds and a fractional volume.
    constexpr double v = .375, rhoA = 1.155, rhoB = .945, sum = rhoA + rhoB;
    constexpr double x0 = (.04 * rhoA + .02 * rhoB) / sum;
    constexpr double y0 = (-.01 * rhoA + .03 * rhoB) / sum;
    constexpr double z0 = (.02 * rhoA - .01 * rhoB) / sum;
    double const cu = x0 + y * y0 + d3q19::cz[q] * z0;
    double const even = EquilibriumFromProjection(w, cu, sum / 2, x0, y0, z0) +
                        EquilibriumFromProjection(w, -cu, sum / 2, x0, y0, z0);
    auto const partial = pg::initialOutgoing(v * a, v * b, v * even);
    // Odd terms vanish in the opposed pair, leaving only the quadratic.
    double const c = .031 + y * .008 + d3q19::cz[q] * .0065;
    constexpr double u2 = .031 * .031 + .008 * .008 + .0065 * .0065;
    double const expected = 1.05 * w * (2 + 9 * c * c - 3 * u2);
    AMREX_ALWAYS_ASSERT(std::abs(partial.toA - v * (expected - a)) < 1.e-15 &&
                        std::abs(partial.toB - v * (expected - b)) < 1.e-15);
    AMREX_ALWAYS_ASSERT(std::abs(out.toA - b) < 1.e-15 &&
                        std::abs(out.toB - a) < 1.e-15);
    inA += a;
    inB += b;
    toA += out.toA;
    toB += out.toB;
    rawXY += y * (a + raw.toA);
    xy += y * (a + out.toA);
  }
  // A solid-wall balance (outgoing equals own incoming) would seal this
  // interface and violate normal momentum by 2*(inA-inB).
  double const wallDefect = 2 * (inA - inB);
  AMREX_ALWAYS_ASSERT(
      std::abs(wallDefect - 2 * ux) < 1.e-15 &&
      std::abs(inA - toA - ux) < 1.e-15 && std::abs(toB - inB - ux) < 1.e-15 &&
      std::abs(inA + toA - inB - toB) < 1.e-15 && std::abs(rawXY) < 1.e-15 &&
      std::abs(xy - 4 * shear) < 1.e-15);
  AMREX_ALWAYS_ASSERT(pg::feasibleFace(toA, toA, -xy / 2, 0) &&
                      !pg::feasibleFace(1, .99, 0, 0) &&
                      !pg::feasibleFace(1, 1, .5, -.5) &&
                      !pg::feasibleFace(1, 1, .7, .4));
  Print() << "PG_COLLISION wall_defect=" << wallDefect << " raw_xy=" << rawXY
          << " paired_xy=" << xy << " mass_flux=" << inA - toA << '\n';
}

void checkScatter() {
  // Unit-height triangular prism x+y<=1, split at x=1/2. Analytically
  // integrate the affine profile against (1-x)dx, independently of clip().
  constexpr double rho = 1.02, w = 1. / 36, mean = .02, du = .01;
  constexpr double meanF = .035, grad = .009;
  for (auto mode : {pg::Scatter::S0, pg::Scatter::S1, pg::Scatter::S2}) {
    double total = 0;
    for (int j = 0; j < 2; ++j) {
      auto body = pg::box({.5 * j, 0, 0}, {.5 * (j + 1), 1, 1});
      pg::clip(body, {{1, 1, 0}, 1});
      auto const m = pg::moments(body);
      double const dx = m.first.x / m.volume - 1. / 3;
      double const amount = pg::scatter(mode, 2 * m.volume, meanF / 2, m.volume,
                                        rho, w, mean, du * dx, grad * dx);
      double const slope = mode == pg::Scatter::S2 ? grad
                           : mode == pg::Scatter::S1
                               ? rho * w * (3 + 9 * mean) * du
                               : 0;
      double const expected =
          meanF * (j == 0 ? .375 : .125) + slope * (j == 0 ? -1. : 1.) / 24;
      AMREX_ALWAYS_ASSERT(amount > 0 && std::abs(amount - expected) < 1.e-15);
      total += amount;
    }
    AMREX_ALWAYS_ASSERT(std::abs(total - meanF / 2) < 1.e-15);
    Print() << "PG_SCATTER mode=" << int(mode) << " total=" << total << '\n';
  }
  // Bad gradients must remain visible to the caller, never clipped.
  AMREX_ALWAYS_ASSERT(
      pg::scatter(pg::Scatter::S2, 1, .01, 1, rho, w, mean, 0, -.02) < 0);
}

constexpr int n = 16;
constexpr int links = 2 * n * n * (1 + d3q19::tangential_directions_per_face);

AMREX_GPU_HOST_DEVICE bool inner(int i) { return i >= n / 4 && i < 3 * n / 4; }

CaseDefinition initial(int region) {
  CaseDefinition input;
  input.initial_condition = [=](InitialStateWriter& writer) {
    writer.Fill([=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      double const mark = region >= 0 && region != inner(i) ? .008 : 0.;
      return lbm3d::Moments{1 + .0001 * (i + j + k) + mark,
                            .012 + .0002 * j - mark, .0005 * (i - 8) + mark,
                            .0003 * (k - 5)};
    });
  };
  return input;
}

// In this limit keep every source-to-arrival subvolume separate: the
// combined crossing amount on one full lattice link has V=1. Averaging
// different diagonal links on a face would not reproduce ordinary AA.
struct Link {
  int ax, ay, az, bx, by, bz, q;
};

AMREX_GPU_DEVICE Link linkAt(int id) {
  constexpr auto dirs = d3q19::outgoing_face_directions;
  constexpr auto dx = d3q19::cx, dy = d3q19::cy, dz = d3q19::cz;
  int const j = id % n, k = (id / n) % n, face = (id / (n * n)) % 2;
  int const i = face ? n / 4 - 1 : 3 * n / 4;
  int const q = dirs[face][id / (2 * n * n)];
  return {i, j, k, i + dx[q], (j + dy[q] + n) % n, (k + dz[q] + n) % n, q};
}

class WritePlane final : public PopulationStepCorrection {
  bool const toB;
  Gpu::DeviceVector<pg::PgramPair> const& pairs;

public:
  WritePlane(bool b, Gpu::DeviceVector<pg::PgramPair> const& p)
      : toB(b), pairs(p) {}
  bool RequiresSpongeFreeLevel() const override { return true; }
  void Prepare(DistributionFab const&, PhysicalPopulationReader const&, Real,
               bool) override {}
  void Apply(DistributionFab& next, bool even) override {
    bool const intoB = toB;
    auto const field = next.arrays();
    auto const* data = pairs.data();
    ParallelFor(links, [=] AMREX_GPU_DEVICE(int id) noexcept {
      constexpr auto opp = d3q19::opposite, weights = d3q19::weight_numerators;
      auto const l = linkAt(id);
      bool const atA = even == intoB;
      int const q = atA ? opp[l.q] : l.q;
      double const amount = intoB ? data[id].toB : data[id].toA;
      if (!(amount > 0 && amount <= DBL_MAX))
        amrex::Abort("Invalid Pgram outgoing population");
      field[0](atA ? l.ax : l.bx, atA ? l.ay : l.by, atA ? l.az : l.bz, q) =
          EncodePopulation(amount,
                           Real(weights[q]) / d3q19::weight_denominator);
    });
    Gpu::streamSynchronize();
  }
};

template <class Policy>
void launchGather(LBM3D const& a, LBM3D const& b, pg::PgramPair* result,
                  Policy policy) {
  auto const ra = a.MakePhysicalPopulationReader();
  auto const rb = b.MakePhysicalPopulationReader();
  auto const fa = a.DistributionState().const_arrays();
  auto const fb = b.DistributionState().const_arrays();
  AMREX_ALWAYS_ASSERT(!ra.HasBodyForce() && !rb.HasBodyForce() &&
                      a.RelaxationTime() == b.RelaxationTime());
  // Both levels have the same policy. Effective tau is evaluated locally.
  ParallelFor(links, [=] AMREX_GPU_DEVICE(int id) noexcept {
    constexpr auto opp = d3q19::opposite, weights = d3q19::weight_numerators;
    constexpr auto cx = d3q19::cx, cy = d3q19::cy, cz = d3q19::cz;
    auto const l = linkAt(id);
    int const q = l.q, r = opp[q];
    double x[d3q19::ndir], y[d3q19::ndir];
    ra.ReadPostCollisionCell<false>(fa[0], 0, l.ax, l.ay, l.az, policy, x,
                                    1 << q);
    rb.ReadPostCollisionCell<false>(fb[0], 0, l.bx, l.by, l.bz, policy, y,
                                    1 << r);
    auto const u = ra.ReadMoments(fa[0], 0, l.ax, l.ay, l.az);
    auto const v = rb.ReadMoments(fb[0], 0, l.bx, l.by, l.bz);
    double const rho = (u.rho + v.rho) / 2;
    double const ux = (u.rho * u.ux + v.rho * v.ux) / (2 * rho);
    double const uy = (u.rho * u.uy + v.rho * v.uy) / (2 * rho);
    double const uz = (u.rho * u.uz + v.rho * v.uz) / (2 * rho);
    double const cu = cx[q] * ux + cy[q] * uy + cz[q] * uz;
    double const w = Real(weights[q]) / d3q19::weight_denominator;
    double const evenEq = EquilibriumFromProjection(w, cu, rho, ux, uy, uz) +
                          EquilibriumFromProjection(w, -cu, rho, ux, uy, uz);
    result[id] = pg::transparentAligned(x[q], y[r], evenEq);
  });
}

void gather(LBM3D const& a, LBM3D const& b, pg::PgramPair* result) {
  a.MakePhysicalPopulationReader().WithRelaxation(
      a.RelaxationTime(),
      [&](auto policy) { launchGather(a, b, result, policy); });
  Gpu::streamSynchronize();
}

void run(double tau, double cs) {
  Box const domain(IntVect(0), IntVect(n - 1));
  Geometry geom(domain, RealBox(0., 0., 0., n, n, n), 0,
                Array<int, 3>{1, 1, 1});
  BoxArray boxes(domain);
  GridLayout const grid{boxes, DistributionMapping(boxes)};
  PhysicsParameters physics;
  physics.relaxation.cs = cs;
  double const nu = (tau - .5) / 3;
  LBM3D reference(nu, physics, initial(-1), geom, grid);
  LBM3D a(nu, physics, initial(0), geom, grid);
  LBM3D b(nu, physics, initial(1), geom, grid);
  reference.InitData();
  a.InitData();
  b.InitData();
  Gpu::DeviceVector<pg::PgramPair> pairs;
  pairs.resize(links, amrex::GrowthStrategy::Exact);
  WritePlane toA(false, pairs), toB(true, pairs);
  MultiRegionDriver driver(
      {{"stationary", &a, {}, &toA, 0}, {"rotor", &b, {}, &toB, 1}});
  for (int step = 1; step <= 4; ++step) {
    driver.Advance([&](auto const&) { gather(a, b, pairs.data()); });
    reference.AdvanceOneStep();
    auto const f = a.DistributionState().const_arrays();
    auto const g = b.DistributionState().const_arrays();
    auto const h = reference.DistributionState().const_arrays();
    auto const ra = a.MakePhysicalPopulationReader();
    auto const rb = b.MakePhysicalPopulationReader();
    auto const rr = reference.MakePhysicalPopulationReader();
    Long const diff =
        ParReduce(TypeList<ReduceOpSum>{}, TypeList<Long>{},
                  reference.DistributionState(), IntVect(0),
                  [=] AMREX_GPU_DEVICE(int box, int i, int j,
                                       int k) noexcept -> GpuTuple<Long> {
                    Long bad = 0;
                    for (int q = 0; q < d3q19::ndir; ++q) {
                      double const x = inner(i) ? rb.Read(g[box], i, j, k, q)
                                                : ra.Read(f[box], i, j, k, q);
                      bad += !(x > 0 && x == rr.Read(h[box], i, j, k, q));
                    }
                    return {bad};
                  });
    Print() << "PG_ALIGNED tau=" << tau << " cs=" << cs << " step=" << step
            << " links=" << links << " mismatches=" << diff << '\n';
    AMREX_ALWAYS_ASSERT(diff == 0);
  }
}
} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    AMREX_ALWAYS_ASSERT(amrex::ParallelDescriptor::NProcs() == 1);
    checkCollision();
    checkScatter();
    run(1, 0);
    run(.501527887, 0);
    run(.500144, .16);
  }
  amrex::Finalize();
}
