// Exercise the production AA phases on the stationary side of a curved
// transfer. Inactive cells inside the sphere are addressable halo support.
// Changing their initial condition must not affect any active population.
#include "PgramStatorSlots.H"
#include "PgramPeer.H"
#include <fstream>
#include <memory>
#include <AMReX_ParmParse.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <PhysicalPopulations.H>
#include <PopulationStepCorrection.H>
#include <AMReX.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_Print.H>
#include <limits>
#include <vector>

namespace {
using namespace lbm3d;
namespace pg = lbm3d::sliding::pgram;
namespace si = lbm3d::sliding;
constexpr int n = 32;
constexpr pg::Grid grid{n, n, n};
constexpr double spin = .001;
constexpr auto timing(bool incoming) {
  return incoming ? pg::Phase::Midpoint : pg::Phase::Integrated;
}
constexpr auto scatter = pg::Scatter::S2;
// Dense, independent valid-cell oracle for this small single-rank audit.
// The correction itself binds only the sparse Pgram rows and supports.
struct Blocks {
  int const* local;
  AMREX_GPU_HOST_DEVICE int operator()(int i, int j, int k) const {
    return local[i + n * (j + n * k)];
  }
};

pg::Device<int> auditMap(DistributionFab const& field) {
  pg::Host<int> local(grid.size(), -1);
  for (amrex::MFIter it(field); it.isValid(); ++it)
    for (amrex::BoxIterator p(it.validbox()); p.ok(); ++p) {
      auto const& a = p();
      auto& id = local[a[0] + n * (a[1] + n * a[2])];
      AMREX_ALWAYS_ASSERT(id == -1);
      id = it.LocalIndex();
    }
  AMREX_ALWAYS_ASSERT(std::find(local.begin(), local.end(), -1) == local.end());
  return pg::upload(local);
}

AMREX_GPU_HOST_DEVICE Moments profile(int i, int j, int k) {
  return {1. + .00001 * (i + j + k), .012, .02 + .0001 * i, -.006 + .0001 * j};
}
class Couple final : public PopulationStepCorrection {
  pg::Flow& flow;
  pg::StatorSlots slots;
  pg::Phase phase;
  int step = 0;

public:
  template <class Policy>
  void gather(DistributionFab const& state, PhysicalPopulationReader physical,
              bool even, Policy policy) {
    auto ex = flow.exchange(step * spin, spin, scatter, phase, 1);
    ex.reversed = !even;
    slots.check(state);
    auto const lo = slots.lower();
    auto const* reads = slots.reads().data();
    auto data = state.const_arrays();
    double mix = step > 1 ? flow.mix : 0.;
    amrex::ParallelFor(
        int(slots.reads().size()), [=] AMREX_GPU_DEVICE(int r) noexcept {
          int const id = reads[r].site, b = reads[r].fab;
          auto site = ex.nodes[id];
          int const index = site.index;
          auto const a = pg::StatorSlots::location(ex.grid, lo, index);
          int const i = a[0], j = a[1], k = a[2];
          auto m = physical.ReadMoments(data[b], b, i, j, k);
          pg::State u{m.rho - 1, m.rho * m.ux, m.rho * m.uy, m.rho * m.uz};
          ex.next[id] = u;
          double f[19];
          physical.ReadPostCollisionCell<false>(data[b], b, i, j, k, policy, f);
          si::Stress stress{};
          auto pos = ex.grid.centre(index);
          // Unfiltered incident traces must use the tensor of the same stored
          // populations as the AA packet, including on the cut cells.
          bool const project = ex.postK && (ex.incident || site.band < 0);
          for (int q = 0; q < 19; ++q) {
            double v = f[q] - si::weight(q);
            ex.outgoing[ex.slot(id, q, ex.reversed)] = v;
            if (project)
              pg::receive(stress, q,
                          v - pg::population(u, pos, ex.poseAt[0].before, q));
          }
          if (ex.incident)
            ex.outK[site.stress] = stress;
          else if (project) {
            si::Stress filtered{};
            filtered.add(1 - mix, stress);
            filtered.add(mix, ex.postK[site.stress]);
            ex.outK[site.stress] = filtered;
          }
        });
  }

  // On capped geometries Pgram regularizes the *post*-collision stress.
  // The stator level, however, consumes an incoming (pre-collision) cell.
  // For local Smagorinsky relaxation the low-tau root satisfies
  // (tau - tau0)(1 - tau) = 4.5 Cs^2 |K_post| / rho.
  // Verify every reconstructed direction with the solver's collision
  // before any rounding to the configured storage precision.
  template <class Policy> void arrivals(bool even, Policy policy) {
    auto ex = flow.exchange(step * spin, spin, scatter, phase, 1);
    amrex::ParallelFor(
        int(flow.rows.size()), [=] AMREX_GPU_DEVICE(int row) noexcept {
          constexpr auto cx = d3q19::cx, cy = d3q19::cy, cz = d3q19::cz;
          int id = ex.rows[row].site;
          auto a = ex.nodes[id];
          if (a.side)
            return;
          auto r = ex.grid.centre(a.index);
          auto u = ex.next[id];
          double residual[19], incoming[19];
          si::Stress k{};
          for (int q = 0; q < 19; ++q) {
            double value = ex.outgoing[ex.slot(id, q, even)];
            double eq = pg::population(u, r, ex.poseAt[0].after, q);
            residual[q] = value - eq;
            pg::receive(k, q, residual[q]);
            incoming[q] = si::weight(q) + eq;
          }
          double const t = ex.model.tau, c = ex.model.cs;
          double const rhs = 4.5 * c * c * pg::magnitude(k) / (1. + u.r);
          double const disc = (1. - t) * (1. - t) - 4. * rhs;
          if (!(disc > std::numeric_limits<double>::epsilon())) {
            amrex::Gpu::Atomic::CAS(ex.failure, 0, 10);
            return;
          }
          double const tau = t + 2. * rhs / (1. - t + std::sqrt(disc));
          for (int q = 0; q < 19; ++q)
            incoming[q] += residual[q] * (tau / (tau - 1.));
          CellCollision<false> const collision(incoming, cx.data(), cy.data(),
                                               cz.data(), policy, {},
                                               EquilibriumSponge{}, 0.);
          for (int q = 0; q < 19; ++q) {
            double w = si::weight(q);
            auto& dst = ex.outgoing[ex.slot(id, q, even)];
            auto post = collision.PopulationAfterCollision(
                incoming[q], w, cx[q], cy[q], cz[q], q);
            if (!(incoming[q] > 0 && incoming[q] < 1 &&
                  std::abs(post - (dst + w)) < 1.e-12))
              amrex::Gpu::Atomic::CAS(ex.failure, 0, 11);
            dst = incoming[q] - w;
          }
        });
  }
  Couple(pg::Flow& f, pg::Layout const& plan, LBM3D const& level)
      : flow(f), slots(plan, level.DistributionState(), level.DomainGeometry()),
        phase(timing(!f.incident.empty())) {
    AMREX_ALWAYS_ASSERT(flow.owner == plan.owner);
    AMREX_ALWAYS_ASSERT(flow.peer || amrex::ParallelDescriptor::NProcs() == 1);
  }
  auto crossingCount() const { return slots.crossingCount(); }
  bool RequiresSpongeFreeLevel() const override { return true; }
  void Prepare(DistributionFab const& state,
               PhysicalPopulationReader const& reader, double tau,
               bool even) override {
    AMREX_ALWAYS_ASSERT(even == (step % 2 == 0) && !reader.HasBodyForce());
    if (flow.owner != 1)
      reader.WithRelaxation(
          tau, [&](auto policy) { gather(state, reader, even, policy); });
    // Use the same AA stream kernel on both sides, whether co-located
    // or split. The rotor rank contains no external stator cells.
    flow.advance<true>(step, spin, scatter, phase, 1, 0.);
    if (flow.capped)
      reader.WithRelaxation(tau, [&](auto policy) { arrivals(even, policy); });
    amrex::Gpu::streamSynchronize();
    AMREX_ALWAYS_ASSERT(flow.failure.dataValue() == 0 &&
                        flow.worst.dataValue() < 1.e-12 &&
                        flow.readback.dataValue() < 1.e-12);
  }
  void Apply(DistributionFab& next, bool even) override {
    AMREX_ALWAYS_ASSERT(even == (step % 2 == 0));
    auto ex = flow.exchange(step * spin, spin, scatter, phase, 1);
    slots.write(next, even, [=] AMREX_GPU_DEVICE(int id, int q) noexcept {
      double w = si::weight(q);
      return EncodePopulation(w + ex.outgoing[ex.slot(id, q, even)], w);
    });
    ++step;
  }
};
// Only include stator rows and their existing gradient supports. A direct
// neighbour of a row belongs to the same stencil. Chords must be covered
// too, even if they have no intermediate collision on the stator.
void compact(pg::Layout& l) {
  std::vector<int> local(l.nodes.size(), -1);
  for (auto r : l.rows)
    local[r.site] = 0;
  for (auto t : l.stencil)
    local[t.site] = 0;
  for (auto h : l.chords) {
    AMREX_ALWAYS_ASSERT(local.at(l.find(h.sourceIndex, 0)) >= 0);
    AMREX_ALWAYS_ASSERT(local.at(l.find(h.targetIndex, 0)) >= 0);
  }
  int count = 0;
  auto before = l.nodes.size();
  for (int i = 0; i < int(before); ++i) {
    auto a = l.nodes[i];
    auto& slot = l.lookup[a.index + grid.size() * a.side];
    AMREX_ALWAYS_ASSERT(slot == i);
    if (!a.side && local[i] < 0) {
      slot = -2; // valid production cell with no Pgram mirror
      continue;
    }
    local[i] = slot = count;
    l.nodes[count++] = a;
  }
  AMREX_ALWAYS_ASSERT(count < int(before));
  l.nodes.resize(count);
  for (auto& r : l.rows) {
    r.site = local[r.site];
    auto const& node = l.nodes[r.site];
    if (!node.side)
      for (int q = 0; q < 19; ++q)
        AMREX_ALWAYS_ASSERT(l.find(grid.move(node.index, q), 0) != -2);
  }
  for (auto& t : l.stencil)
    t.site = local[t.site];
  for (auto& f : l.fragments) {
    f.inner = local[f.inner];
    f.outer = local[f.outer];
    AMREX_ALWAYS_ASSERT(f.inner >= 0 && f.outer >= 0);
  }
  amrex::Print() << "PG_COMPACT " << before << " " << count << " "
                 << (before - count) * 19 * sizeof(double) << std::endl;
}
// Test-only comparison: propagate the independent stress history both
// before storage and through the physical AA reader. Separate FP32 rounding
// from an algorithmic mismatch in the temporal recurrence.
using Errors = amrex::GpuArray<double, 5>;
template <class Policy>
void verifyHistory(pg::Flow& flow, LBM3D const& level, Blocks box, int step,
                   Policy policy, si::Stress* history, Errors* peak,
                   double const* prediction) {
  auto physical = level.MakePhysicalPopulationReader();
  auto ex = flow.exchange(step * spin, spin, scatter,
                          timing(!flow.incident.empty()), 1);
  auto field = level.DistributionState().const_arrays();
  double mix = step == 1 ? 0. : flow.mix;
  amrex::ParallelFor(int(flow.rows.size()), [=] AMREX_GPU_DEVICE(
                                                int row) noexcept {
    constexpr auto cx = d3q19::cx, cy = d3q19::cy, cz = d3q19::cz;
    int id = ex.rows[row].site;
    auto a = ex.nodes[id];
    if (a.side)
      return;
    int i = a.index % n, j = a.index / n % n, k = a.index / (n * n),
        b = box(i, j, k);
    // differentiate() snapshots the tensor used by Surfel sampling.
    // Compare to the previous step's independent, encoded production read.
    if (ex.incident && step > 1) {
      auto d = ex.gradientK[row].value;
      d.add(-1., history[2 * row + 1]);
      double err = pg::magnitude(d);
      if (!(err < 1.e-12))
        amrex::Gpu::Atomic::CAS(ex.failure, 0, 16);
      amrex::Gpu::Atomic::Max(&(*peak)[3], err);
    }
    double input[19], stored[19];
    physical.ReadPostCollisionCell<false>(field[b], b, i, j, k, policy, stored);
    for (int q = 0; q < 19; ++q)
      input[q] = si::weight(q) + ex.outgoing[ex.slot(id, q, step % 2)];
    // Rebuild each unfiltered arrival from the old solver collision and
    // realized patches. Accumulate the patch contribution first so a
    // moment-only reconstruction cannot pass the direction-by-direction test.
    if (ex.incident) {
      double amount[19]{};
      auto const& line = ex.rows[row];
      for (int k = line.begin; k < line.end; ++k) {
        auto e = ex.entries[k];
        amount[ex.beams[e.beam].q] += ex.raw[e.piece].amount[0];
      }
      for (int q = 0; q < 19; ++q) {
        constexpr auto opposite = d3q19::opposite;
        int const src = ex.grid.move(a.index, opposite[q]);
        int const donor = ex.lookup[src];
        double v = 0.;
        if (donor >= 0) {
          v = prediction[19 * a.index + q] - si::weight(q);
          int const band = ex.nodes[donor].band;
          if (band >= 0) {
            auto d = ex.direct[19 * band + q];
            auto p = ex.grid.centre(src);
            auto pose = ex.poseAt[0].before;
            v = v * d.volume + ex.slopeK(donor, d.offset, p, pose, q) +
                pg::tangent(ex.bandState[band], ex.slopes[band].shift(d.offset),
                            p, pose, q);
          }
        }
        double err = std::abs((input[q] - si::weight(q)) -
                              (amount[q] + v) / ex.cuts[row].volume);
        if (!(err < 1.e-12))
          amrex::Gpu::Atomic::CAS(ex.failure, 0, 17);
        amrex::Gpu::Atomic::Max(&(*peak)[4], err);
      }
    }
    for (int mode = 0; mode < 2; ++mode) {
      if (mode)
        for (int q = 0; q < 19; ++q) {
          auto w = si::weight(q);
          input[q] = DecodePopulation(EncodePopulation(input[q], w), w);
        }
      CellCollision<false> const collision(input, cx.data(), cy.data(),
                                           cz.data(), policy, {},
                                           EquilibriumSponge{}, 0.);
      auto m = ComputeMoments(input, cx.data(), cy.data(), cz.data());
      si::Stress k{};
      for (int q = 0; q < 19; ++q) {
        double w = si::weight(q);
        double post = collision.PopulationAfterCollision(input[q], w, cx[q],
                                                         cy[q], cz[q], q);
        double eq =
            Equilibrium(w, cx[q], cy[q], cz[q], m.rho, m.ux, m.uy, m.uz);
        if (mode) {
          double err = std::abs(post - stored[q]);
          if (!(err < 1.e-12))
            amrex::Gpu::Atomic::CAS(ex.failure, 0, 13);
          amrex::Gpu::Atomic::Max(&(*peak)[2], err);
        }
        pg::receive(k, q, (mode ? stored[q] : post) - eq);
      }
      auto& old = history[2 * row + mode];
      si::Stress updated{};
      updated.add(1. - mix, k);
      updated.add(mix, old);
      old = updated;
      updated.add(-1., ex.postK[a.stress]);
      double err = pg::magnitude(updated);
      if (!std::isfinite(err) || (!mode && !(err < 1.e-12)))
        amrex::Gpu::Atomic::CAS(ex.failure, 0, 14);
      amrex::Gpu::Atomic::Max(&(*peak)[mode], err);
    }
  });
}
// Standalone conservation oracle, never part of the coupling workspace.
// Scatter every full-cell prediction from the old physical field. Only the
// cut rows may replace it. Compute the periodic moment directly from the
// two lever arms, independently of Exchange::periodic.
AMREX_GPU_DEVICE pg::Column rotorBalance(pg::Exchange ex, int id, si::Pose now,
                                         si::Pose after, int step) {
  auto x = ex.grid.centre(ex.nodes[id].index);
  auto r = now.rotate({x.y, x.z});
  auto u = ex.old[id];
  pg::Column macro{{u.r, u.x, u.y, u.z, r.y * u.z - r.z * u.y}}, raw{};
  for (int q = 0; q < 19; ++q) {
    double f = ex.outgoing[ex.slot(id, q, step % 2)];
    raw.add(f, pg::column(after, pg::shift(x, q), q));
  }
  for (int j = 0; j < 5; ++j)
    if (!(std::abs(raw.a[j] - macro.a[j]) < 1.e-12))
      amrex::Gpu::Atomic::CAS(ex.failure, 0, 15);
  return macro;
}
struct Budget {
  pg::Column change{}, rounding{}, bound{};
};
struct Audit {
  pg::Device<double> prediction = pg::workspace<double>(19 * grid.size());
  pg::Device<Budget> sums;
  pg::Host<Budget> host;

  pg::Column accumulated{}, stored{};
  double worstFraction = 0;
  explicit Audit(std::size_t count)
      : sums(pg::workspace<Budget>(count)), host(count) {}

  template <class Policy>
  void before(pg::Exchange ex, LBM3D const& level, Blocks box, int const* keys,
              int step, Policy policy) {
    auto field = level.DistributionState().const_arrays();
    auto physical = level.MakePhysicalPopulationReader();
    auto full = prediction.data();
    auto account = sums.data();
    amrex::ParallelFor(int(sums.size()), [=] AMREX_GPU_DEVICE(
                                             int pos) noexcept {
      int key = keys[pos], id = ex.lookup[key], index = key % ex.grid.size();
      bool rotor = key >= ex.grid.size();
      auto centre = ex.grid.centre(index);
      int band = id < 0 ? -1 : ex.nodes[id].band;
      double volume = band < 0 ? 1. : ex.cuts[band].volume;
      auto& a = account[pos];
      a = {};
      if (rotor) {
        a.change.add(-volume, rotorBalance(ex, id, ex.poseAt[1].before,
                                           ex.poseAt[1].after, step - 1));
        return;
      }
      int i = index % n, j = index / n % n, k = index / (n * n),
          b = box(i, j, k);
      double post[19];
      physical.ReadPostCollisionCell<false>(field[b], b, i, j, k, policy, post);
      auto fixed = ex.poseAt[0].before;
      for (int q = 0; q < 19; ++q) {
        int dest = ex.grid.move(index, q);
        double w = si::weight(q);
        full[19 * dest + q] = post[q];
        auto old = pg::column(fixed, centre, q);
        auto next = pg::column(fixed, ex.grid.centre(dest), q);
        a.change.add(-volume * (physical.Read(field[b], i, j, k, q) - w), old);
        a.change.a[4] -= (post[q] - w) * (next.a[4] - old.a[4]);
      }
    });
  }

  void check(int step) {
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, sums.begin(), sums.end(),
                     host.begin());
    pg::Column actual{}, round{}, bound{};
    for (auto const& a : host) {
      actual.add(1., a.change);
      round.add(1., a.rounding);
      bound.add(1., a.bound);
    }
    accumulated.add(1., actual);
    stored.add(1., round);
    double peak = 0.;
    for (int j = 0; j < 5; ++j) {
      double err = std::abs(actual.a[j] - round.a[j]) / grid.size();
      // One FP32 offset store on the stator. Check the signed observed
      // balance against an independent component-wise storage envelope.
      AMREX_ALWAYS_ASSERT(std::isfinite(err) && bound.a[j] > 0. &&
                          std::abs(actual.a[j]) <= bound.a[j]);
      worstFraction =
          std::max(worstFraction, std::abs(actual.a[j]) / bound.a[j]);
      peak = std::max(peak, err);
    }
    amrex::Print() << "PG_STATOR_BUDGET " << step << " " << peak << " "
                   << round.a[0] / grid.size() << " "
                   << round.a[1] / grid.size() << " "
                   << round.a[2] / grid.size() << " "
                   << round.a[3] / grid.size() << " "
                   << round.a[4] / grid.size() << std::endl;
    AMREX_ALWAYS_ASSERT(peak < 1.e-11);
  }
  void finish(int steps) const {
    double peak = 0.;
    for (int j = 0; j < 5; ++j)
      peak = std::max(peak,
                      std::abs(accumulated.a[j] - stored.a[j]) / grid.size());
    amrex::Print() << "PG_STATOR_SUM " << steps << " " << worstFraction << " "
                   << peak;
    for (double x : accumulated.a)
      amrex::Print() << " " << x / grid.size();
    amrex::Print() << std::endl;
    AMREX_ALWAYS_ASSERT(peak < 1.e-11);
  }
};
pg::Host<pg::State> initial(pg::Layout const& plan) {
  pg::Host<pg::State> data;
  for (auto const& a : plan.nodes) {
    int t = a.index;
    auto m = profile(t % n, t / n % n, t / (n * n));
    data.push_back({m.rho - 1, m.rho * m.ux, m.rho * m.uy, m.rho * m.uz});
  }
  return data;
}

pg::Exchange initialize(pg::Flow& flow, pg::Layout const& plan, bool incoming) {
  auto const phase = timing(incoming);
  flow.enableAA(plan, incoming);
  if (incoming)
    AMREX_ALWAYS_ASSERT(flow.model.active() &&
                        flow.incident.size() == 2 * plan.patches.size() &&
                        !flow.capped && flow.exteriorChord == plan.capped &&
                        flow.mix == 0. && flow.beta == 0. && flow.taps.empty());
  auto ex = flow.exchange(0, spin, scatter, phase, 1);
  amrex::ParallelFor(ex.count,
                     [=] AMREX_GPU_DEVICE(int i) noexcept { ex.beginAA(i); });
  return ex;
}

using Snapshot = std::vector<double>;
Snapshot run(pg::Layout const& plan, pg::Relax law, double mark,
             pg::Device<int> const& canonical, bool incoming,
             bool irregular = false, bool report = false) {
  auto const phase = timing(incoming);
  amrex::Box domain(amrex::IntVect(0), amrex::IntVect(n - 1));
  amrex::Geometry geom(domain, amrex::RealBox(0., 0., 0., n, n, n), 0,
                       amrex::Array<int, 3>{1, 1, 1});
  amrex::BoxArray boxes(domain);
  boxes.maxSize(irregular ? 13 : n / 2);
  pg::Flow flow(plan, initial(plan), law, true);
  auto ex = initialize(flow, plan, incoming);
  auto lookup = flow.lookup.data();
  CaseDefinition input;
  input.initial_condition = [=](InitialStateWriter& writer) {
    writer.Fill([=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      auto m = profile(i, j, k);
      if (lookup[i + n * (j + n * k)] == -1)
        m.uy += mark;
      return m;
    });
  };
  PhysicsParameters physics;
  physics.relaxation.cs = law.cs;
  GridLayout layout{boxes, amrex::DistributionMapping(boxes)};
  LBM3D level((law.tau - .5) / 3, physics, input, geom, layout);
  level.InitData();
  Couple couple(flow, plan, level);
  AMREX_ALWAYS_ASSERT(couple.crossingCount() > 0);
  if (report)
    amrex::Print() << "PG_CROSS_BLOCK " << couple.crossingCount() << std::endl;
  auto const oracle = auditMap(level.DistributionState());
  Blocks box{oracle.data()};
  if (irregular)
    amrex::Print() << "PG_IRREGULAR " << boxes.size() << " "
                   << couple.crossingCount() << std::endl;
  auto actual = pg::workspace<double>(19 * canonical.size());
  auto keys = canonical.data();
  auto out = actual.data();
  amrex::Gpu::DeviceScalar<Errors> peak(Errors{});
  auto saved =
      pg::upload(pg::Host<si::Stress>(law.active() ? 2 * plan.rows.size() : 0));
  Snapshot history;
  Audit audit(canonical.size());
  auto full = audit.prediction.data();
  auto account = audit.sums.data();
  int crossing = int(std::ceil(2 * std::acos(-1.) / (plan.sectors * spin) +
                               (incoming ? .5 : 0.)));
  int steps = law.cs > 0 ? 96 : 4;
  AMREX_ALWAYS_ASSERT(steps == 4 || (crossing > 5 && crossing + 1 < steps));
  for (int step = 1; step <= steps; ++step) {
    ex = flow.exchange((step - 1) * spin, spin, scatter, phase, 1);
    level.MakePhysicalPopulationReader().WithRelaxation(
        level.RelaxationTime(),
        [&](auto policy) { audit.before(ex, level, box, keys, step, policy); });
    level.AdvanceOneStep(&couple);
    auto physical = level.MakePhysicalPopulationReader();
    auto field = level.DistributionState().const_arrays();
    amrex::Gpu::DeviceScalar<int> bad(0);
    auto error = bad.dataPtr();
    auto endPose = si::pose(spin, (step + 1) * spin, true);
    amrex::ParallelFor(int(canonical.size()), [=] AMREX_GPU_DEVICE(
                                                  int pos) noexcept {
      int key = keys[pos], id = ex.lookup[key], index = key % ex.grid.size();
      bool rotor = key >= ex.grid.size();
      int i = index % n, j = index / n % n, k = index / (n * n);
      int band = id < 0 ? -1 : ex.nodes[id].band;
      double volume = band < 0 ? 1. : ex.cuts[band].volume;
      auto centre = ex.grid.centre(index);
      if (rotor)
        account[pos].change.add(
            volume, rotorBalance(ex, id, ex.poseAt[1].after, endPose, step));
      for (int q = 0; q < 19; ++q) {
        auto v = rotor ? ex.outgoing[ex.slot(id, q, step % 2)]
                       : physical.Read(field[box(i, j, k)], i, j, k, q);
        out[19 * pos + q] = v;
        if (!std::isfinite(v))
          amrex::Gpu::Atomic::Add(error, 1);
        if (!rotor) {
          double w = si::weight(q);
          double expected = band < 0
                                ? full[19 * index + q]
                                : ex.outgoing[ex.slot(id, q, step % 2)] + w;
          double encoded = DecodePopulation(EncodePopulation(expected, w), w);
          if (v != encoded)
            amrex::Gpu::Atomic::Add(error, 1);
          auto m = pg::column(ex.poseAt[0].after, centre, q);
          account[pos].change.add(volume * (v - w), m);
          account[pos].rounding.add(volume * (encoded - expected), m);
          double bound = std::numeric_limits<Population>::epsilon() *
                             std::abs(expected - w) +
                         4. * std::numeric_limits<double>::epsilon();
          for (int j = 0; j < 5; ++j)
            account[pos].bound.a[j] += volume * bound * std::abs(m.a[j]);
        }
      }
    });
    if (law.active()) {
      physical.WithRelaxation(level.RelaxationTime(), [&](auto policy) {
        verifyHistory(flow, level, box, step, policy, saved.data(),
                      peak.dataPtr(), full);
      });
    }
    audit.check(step);
    auto count = bad.dataValue();
    amrex::Print() << "PG_STATOR " << law.tau << " " << law.cs << " " << mark
                   << " " << step << " " << count << std::endl;
    AMREX_ALWAYS_ASSERT(!count && flow.failure.dataValue() == 0);
    // Keep the parity pair, sector change and endpoint for independent
    // complete/compact/poisoned comparisons. Audit every intermediate step.
    if (step > 4 && std::abs(step - crossing) > 1 && step != steps)
      continue;
    auto first = history.size();
    history.resize(first + actual.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, actual.begin(), actual.end(),
                     history.begin() + first);
  }
  audit.finish(steps);
  if (law.active()) {
    auto p = peak.dataValue();
    if (incoming)
      amrex::Print() << "PG_STATOR_SYNC " << p[3] << " " << p[4] << std::endl;
    amrex::Print() << "PG_STATOR_HISTORY " << law.tau << " " << law.cs << " "
                   << mark << " " << p[0] << " " << p[1] << " " << p[2]
                   << std::endl;
  }
  return history;
}

// Distinct exactly representable deviations per target, direction and step.
// No reflected or rotor physics is inferred from this ownership test.
AMREX_GPU_HOST_DEVICE Population tag(int index, int q, int oldStep) {
  double const w = si::weight(q);
  int const key = 19 * (oldStep * n * n * n + index) + q + 1;
  return EncodePopulation(w + key * 0x1p-35, w);
}

struct RouteProbe final : PopulationStepCorrection {
  pg::StatorSlots slots;
  pg::Device<int> indices;
  int step = 0;
  bool firstEven = true;
  int const* active;
  RouteProbe(pg::Layout const& plan, LBM3D const& level, int const* mask)
      : slots(plan, level.DistributionState(), level.DomainGeometry()),
        active(mask) {
    pg::Host<int> ids;
    for (auto const& node : plan.nodes)
      ids.push_back(node.index);
    indices = pg::upload(ids);
  }
  bool RequiresSpongeFreeLevel() const override { return true; }
  void Prepare(DistributionFab const& old,
               PhysicalPopulationReader const& reader, double,
               bool even) override {
    AMREX_ALWAYS_ASSERT(even == (firstEven == (step % 2 == 0)));
    slots.check(old);
    auto const data = old.const_arrays();
    auto const* ids = indices.data();
    auto const* mask = active;
    auto const* reads = slots.reads().data();
    auto const lo = slots.lower();
    auto const g = grid;
    int const prev = step - 1;
    amrex::Gpu::DeviceScalar<int> errors(0);
    auto* bad = errors.dataPtr();
    amrex::ParallelFor(
        int(slots.reads().size()), [=] AMREX_GPU_DEVICE(int r) noexcept {
          auto const s = reads[r];
          int const index = ids[s.site];
          auto const a = pg::StatorSlots::location(g, lo, index);
          for (int q = 0; q < 19; ++q) {
            auto const w = si::weight(q);
            auto const v = reader.Read(data[s.fab], a[0], a[1], a[2], q);
            bool ok = std::isfinite(v);
            if (prev < 0)
              ok = std::abs(v - w) < 1.e-14;
            else if (mask[index])
              ok = v == DecodePopulation(tag(index, q, prev), w);
            if (!ok)
              amrex::Gpu::Atomic::Add(bad, 1);
          }
        });
    AMREX_ALWAYS_ASSERT(errors.dataValue() == 0);
  }
  void Apply(DistributionFab& next, bool even) override {
    auto const* ids = indices.data();
    int const tick = step;
    slots.write(next, even, [=] AMREX_GPU_DEVICE(int id, int q) noexcept {
      return tag(ids[id], q, tick);
    });
    ++step;
  }
};

void verifyRoutes() {
  namespace pd = amrex::ParallelDescriptor;
  int const ranks = pd::NProcs();
  AMREX_ALWAYS_ASSERT(ranks == 1 || ranks == 2);
  pg::Layout plan(grid, {2, 12.}, 80, true, spin, pg::Phase::Midpoint, 1,
                  pg::SlopeFit::Volume);
  compact(plan);
  pg::Host<int> labels(grid.size(), 0);
  int count = 0;
  for (auto const& a : plan.nodes)
    if (!a.side && a.band >= 0) {
      labels[a.index] = 1;
      ++count;
    }
  auto const active = pg::upload(labels);
  auto const* mask = active.data();
  amrex::IntVect const lo(-3, 2, 5);
  amrex::Box const domain(lo, lo + amrex::IntVect(n - 1));
  amrex::Geometry geom(domain, amrex::RealBox(0., 0., 0., n, n, n), 0,
                       amrex::Array<int, 3>{1, 1, 1});
  for (bool idle : {false, true}) {
    amrex::BoxArray boxes(domain);
    if (idle) {
      auto outer = domain;
      auto strip = outer.chop(0, lo[0] + 1);
      amrex::Box const split[]{strip, outer};
      boxes = amrex::BoxArray(split, 2);
    } else {
      boxes.maxSize(13);
    }
    amrex::Vector<int> owners(boxes.size());
    for (int i = 0; i < boxes.size(); ++i)
      owners[i] = (i + 1) % ranks;
    CaseDefinition input;
    input.initial_condition = [](InitialStateWriter& writer) {
      writer.Fill([] AMREX_GPU_DEVICE(int, int, int) noexcept {
        return Moments{1., 0., 0., 0.};
      });
    };
    GridLayout layout{boxes, amrex::DistributionMapping(owners)};
    // Check untouched cells at each parity before tags can propagate.
    for (int first : {0, 1}) {
      LBM3D level(.01, PhysicsParameters{}, input, geom, layout);
      level.InitData();
      RouteProbe probe(plan, level, mask);
      int rows = int(probe.slots.rowCount());
      int remote = int(probe.slots.remoteCount());
      int reads = int(probe.slots.reads().size());
      if (idle && ranks == 2 && pd::MyProc() == 0)
        AMREX_ALWAYS_ASSERT(!rows && !reads);
      pd::ReduceIntSum(rows);
      pd::ReduceIntSum(reads);
      pd::ReduceIntSum(remote);
      AMREX_ALWAYS_ASSERT(rows == count && reads > rows &&
                          (remote > 0) == (!idle && ranks == 2));
      if (first)
        level.AdvanceOneStep();
      probe.firstEven = !first;
      for (int t = 0; t < 4; ++t) {
        level.AdvanceOneStep(&probe);
        auto reader = level.MakePhysicalPopulationReader();
        amrex::Gpu::DeviceScalar<int> errors(0);
        auto* bad = errors.dataPtr();
        auto const& state = level.DistributionState();
        for (amrex::MFIter it(state); it.isValid(); ++it) {
          auto field = state.const_array(it);
          amrex::ParallelFor(it.validbox(), [=] AMREX_GPU_DEVICE(
                                                int i, int j, int k) noexcept {
            int const id = i - lo[0] + n * (j - lo[1] + n * (k - lo[2]));
            if (!mask[id] && t)
              return;
            for (int q = 0; q < 19; ++q) {
              auto const w = si::weight(q);
              auto const v = reader.Read(field, i, j, k, q);
              if (!(mask[id] ? v == DecodePopulation(tag(id, q, t), w)
                             : std::abs(v - w) < 1.e-14))
                amrex::Gpu::Atomic::Add(bad, 1);
            }
          });
        }
        int failures = errors.dataValue();
        pd::ReduceIntSum(failures);
        AMREX_ALWAYS_ASSERT(!failures);
      }
      amrex::Print() << "PG_STATOR_ROUTES " << ranks << ' ' << idle << ' '
                     << boxes.size() << ' ' << reads << ' ' << rows << ' '
                     << remote << ' ' << 4 * 19 * rows << ' ' << first
                     << std::endl;
    }
  }
}

// A production AA stator and a native Pgram rotor. In the split test,
// rank 1 has no stator FAB. Only surface records pass through DomainPeer.
void verifyDomains(int steps, int shape, int pulse) {
  namespace pd = amrex::ParallelDescriptor;
  int const ranks = pd::NProcs(), rank = pd::MyProc();
  AMREX_ALWAYS_ASSERT(ranks == 1 || ranks == 2);
  AMREX_ALWAYS_ASSERT(steps > 0 && steps <= 96 && (shape == 1 || shape == 2));
  pg::Layout plan(grid, {shape, 12.}, 80, true, spin, timing(true),
                  shape == 1 ? 2 : 1, pg::SlopeFit::Volume);
  pg::Host<int> keys[2];
  for (auto const& a : plan.nodes)
    keys[a.side].push_back(a.index);
  compact(plan);
  std::unique_ptr<pg::DomainPeer> peer;
  if (ranks == 2) {
    plan.retain(rank);
    peer =
        std::make_unique<pg::DomainPeer>(rank, plan.patches.size(), true, true);
  }
  pg::Relax const law{.500144, .16};
  // Perturb exactly one provider. A stator pulse enters only through
  // the real AA level, never through the initial Pgram mirror.
  auto seed = initial(plan);
  if (pulse == 2)
    for (int i = 0; i < int(plan.nodes.size()); ++i) {
      auto const& a = plan.nodes[i];
      if (a.side && a.band >= 0)
        seed[i].x += 1.e-4 * (1. + seed[i].r);
    }
  pg::Flow flow(plan, seed, law, true, peer.get());
  auto ex = initialize(flow, plan, true);
  amrex::Box domain(amrex::IntVect(0), amrex::IntVect(n - 1));
  amrex::Geometry geom(domain, amrex::RealBox(0., 0., 0., n, n, n), 0,
                       amrex::Array<int, 3>{1, 1, 1});
  amrex::BoxArray boxes(domain);
  boxes.maxSize(13);
  GridLayout layout{
      boxes, amrex::DistributionMapping(amrex::Vector<int>(boxes.size(), 0))};
  CaseDefinition input;
  input.initial_condition = [=](InitialStateWriter& writer) {
    writer.Fill([=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      auto m = profile(i, j, k);
      if (pulse == 1 && !rank) {
        int const id = ex.lookup[i + n * (j + n * k)];
        if (id >= 0 && ex.nodes[id].band >= 0)
          m.ux += 1.e-4;
      }
      return m;
    });
  };
  PhysicsParameters physics;
  physics.relaxation.cs = law.cs;
  LBM3D level((law.tau - .5) / 3, physics, input, geom, layout);
  level.InitData();
  Couple couple(flow, plan, level);
  AMREX_ALWAYS_ASSERT((couple.crossingCount() > 0) == (rank == 0));
  pg::Device<int> oracle;
  if (!rank)
    oracle = auditMap(level.DistributionState());
  Blocks box{oracle.data()};
  for (int step = 1; step <= steps; ++step) {
    level.AdvanceOneStep(&couple);
    if (step > 4 && step != steps && (step < 78 || step > 80))
      continue;
    auto physical = level.MakePhysicalPopulationReader();
    auto field = level.DistributionState().const_arrays();
    ex = flow.exchange((step - 1) * spin, spin, scatter, timing(true), 1);
    for (int side = 0; side < 2; ++side) {
      if (peer && rank != side)
        continue;
      auto ids = pg::upload(keys[side]);
      auto const* indices = ids.data();
      auto values = pg::workspace<double>(26 * ids.size());
      auto* out = values.data();
      amrex::ParallelFor(
          int(ids.size()), [=] AMREX_GPU_DEVICE(int pos) noexcept {
            int const index = indices[pos];
            int const id = ex.lookup[index + ex.stride * side];
            int const i = index % n, j = index / n % n, k = index / (n * n);
            auto* a = out + 26 * pos;
            a[0] = index;
            for (int q = 0; q < 19; ++q)
              a[q + 1] = side ? ex.outgoing[ex.slot(id, q, step % 2)]
                              : physical.Read(field[box(i, j, k)], i, j, k, q);
            int const s = id < 0 ? -1 : ex.nodes[id].stress;
            auto const b = s < 0 ? si::Stress{} : ex.postK[s];
            a[20] = b.xx;
            a[21] = b.xy;
            a[22] = b.xz;
            a[23] = b.yy;
            a[24] = b.yz;
            a[25] = b.zz;
          });
      pg::Host<double> result(values.size());
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, values.begin(), values.end(),
                       result.begin());
      for (double v : result)
        AMREX_ALWAYS_ASSERT(std::isfinite(v));
      std::ofstream file("side-" + std::to_string(side) + "-" +
                             std::to_string(step) + ".bin",
                         std::ios::binary);
      file.exceptions(std::ios::badbit | std::ios::failbit);
      file.write(reinterpret_cast<char const*>(result.data()),
                 result.size() * sizeof(double));
      file.close();
    }
  }
  if (peer)
    AMREX_ALWAYS_ASSERT(peer->bytes() > 0);
  pd::Barrier();
  amrex::Print() << "PG_DOMAINS " << ranks << ' ' << shape << ' ' << steps
                 << ' ' << pulse << ' ' << keys[0].size() << ' '
                 << keys[1].size() << std::endl;
}

void verifyStator() {
  AMREX_ALWAYS_ASSERT(amrex::ParallelDescriptor::NProcs() == 1);
  for (bool incoming : {false, true})
    for (int shape : {1, 2}) {
      auto const phase = timing(incoming);
      amrex::Print() << "PG_STATOR_INCIDENT " << int(incoming) << std::endl;
      amrex::Print() << "PG_STATOR_SHAPE " << shape << std::endl;
      pg::Layout plan(grid, {shape, 12.}, 80, true, spin, phase,
                      shape == 1 ? 2 : 1,
                      incoming ? pg::SlopeFit::Volume : pg::SlopeFit::Anchored);
      std::vector<int> keys;
      for (auto a : plan.nodes)
        keys.push_back(a.index + grid.size() * a.side);
      auto canonical = pg::upload(keys);
      pg::Relax laws[]{{.500144, .16}, {.501527887, 0}, {1., 0}};
      int const cases = incoming ? 2 : 3;
      Snapshot full[3];
      for (int i = 0; i < cases; ++i)
        full[i] = run(plan, laws[i], 0., canonical, incoming, false, i == 0);
      compact(plan);
      for (int i = 0; i < cases; ++i) {
        auto law = laws[i];
        auto b = run(plan, law, 0., canonical, incoming);
        AMREX_ALWAYS_ASSERT(full[i] == b);
        AMREX_ALWAYS_ASSERT(b == run(plan, law, .007, canonical, incoming));
        if (incoming && law.cs > 0)
          AMREX_ALWAYS_ASSERT(b ==
                              run(plan, law, .007, canonical, incoming, true));
        amrex::Print() << "PG_SUPPORT " << law.tau << " " << law.cs << " "
                       << b.size() << std::endl;
      }
    }
}
} // namespace

int main(int argc, char** argv) {
  amrex::Initialize(argc, argv);
  int routes = 0, domains = 0, shape = 2, pulse = 0;
  amrex::ParmParse pp("pg");
  pp.query("routes", routes);
  pp.query("domains", domains);
  pp.query("shape", shape);
  pp.query("pulse", pulse);
  int cfg[]{routes, domains, shape, pulse};
  amrex::ParallelDescriptor::Bcast(cfg, 4, 0);
  AMREX_ALWAYS_ASSERT(cfg[0] == routes && cfg[1] == domains && cfg[2] == shape);
  AMREX_ALWAYS_ASSERT(cfg[3] == pulse && pulse >= 0 && pulse <= 2);
  AMREX_ALWAYS_ASSERT(domains || !pulse);
  if (domains) {
    AMREX_ALWAYS_ASSERT(!routes);
    verifyDomains(domains, shape, pulse);
  } else if (routes) {
    AMREX_ALWAYS_ASSERT(routes == 1);
    verifyRoutes();
  } else {
    verifyStator();
  }
  amrex::Finalize();
}
