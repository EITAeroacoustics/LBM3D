#ifndef LBM3D_TESTS_PGRAM_OPEN_H_
#define LBM3D_TESTS_PGRAM_OPEN_H_

#include "PgramPorts.H"
#include <FixedHierarchyDriver.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <PhysicalPopulations.H>
#include <PopulationStepCorrection.H>
#include <SpongeData.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_Reduce.H>
#include <functional>

namespace lbm3d::sliding::pgram::open_sphere {
using IV = amrex::IntVect;
using Box = amrex::Box;
namespace d3 = lbm3d::d3q19;

// Proper cyclic permutation: (X,Y,Z) = (y,z,x). In fine units the
// production inlet is 4D upstream, the outlet 8D downstream.
inline IV origin() { return IV(96, 96, 96); }
inline Box core() {
  return Box(origin() - IV(47, 47, 23), origin() + IV(46, 46, 22));
}
inline IV location(Grid g, int idx) {
  return origin() + IV(idx / g.nx % g.ny - g.ny / 2,
                       idx / (g.nx * g.ny) - g.nz / 2, idx % g.nx - g.nx / 2);
}
inline int permute(int q) {
  for (int k = 0; k < 19; ++k)
    if (d3::cx[k] == d3::cy[q] && d3::cy[k] == d3::cz[q] &&
        d3::cz[k] == d3::cx[q])
      return k;
  amrex::Abort("Missing rotated D3Q19 velocity");
  return -1;
}

// A one-cell noncolliding rim supplies the ordinary incoming AA links.
// The rim is owned by the production fine level, never counted twice.
inline int reserveRim(Layout& plan) {
  auto const box = core();
  int count = 0;
  for (auto& n : plan.nodes) {
    if (box.contains(location(plan.grid, n.index)))
      continue;
    AMREX_ALWAYS_ASSERT(!n.side && n.band == -1 && n.volume == 1.);
    n.band = Site::covered;
    n.volume = 0;
    ++count;
  }
  for (auto t : plan.stencil)
    AMREX_ALWAYS_ASSERT(plan.nodes[t.site].volume > 0);
  AMREX_ALWAYS_ASSERT(count + box.numPts() == plan.grid.size());
  return count;
}

inline std::unique_ptr<FixedHierarchyDriver> hierarchy(int steps, bool sponge) {
  SolverParameters params(.000048);
  params.max_step = steps / 2;
  params.progress_interval = 512;
  PhysicsParameters physics;
  physics.relaxation.cs = .16;
  std::vector<CaseDefinition> cases(2);
  std::vector<amrex::Geometry> geometry;
  std::vector<GridLayout> layouts;
  Box const domain(IV(0), IV(143, 95, 95));
  Box const patch(origin() - IV(56, 56, 32), origin() + IV(55, 55, 31));
  amrex::RealBox bounds(0., 0., 0., 288., 192., 192.);
  for (int lev = 0; lev < 2; ++lev) {
    auto& c = cases[lev];
    c.initial_condition = [](InitialStateWriter& initial) {
      initial.Fill([] AMREX_GPU_DEVICE(int, int, int) noexcept {
        return lbm3d::Moments{1., .04, 0., 0.};
      });
    };
    using BC = BoundaryCondition;
    c.boundary.lo = {BC::VelocityInlet, BC::FarField, BC::FarField};
    c.boundary.hi = {BC::DensityOutlet, BC::FarField, BC::FarField};
    c.boundary.reference_velocity = {.04, 0., 0.};
    geometry.emplace_back(lev ? amrex::refine(domain, 2) : domain, bounds, 0,
                          amrex::Array<int, 3>{0, 0, 0});
    amrex::BoxArray boxes(lev ? patch : domain);
    layouts.push_back({boxes, amrex::DistributionMapping(boxes)});
  }
  if (sponge) {
    SpongeDefinition definition;
    for (int d = 0; d < 3; ++d) {
      Box lo = domain, hi = domain;
      lo.setBig(d, 11);
      hi.setSmall(d, domain.bigEnd(d) - 11);
      definition.regions.push_back({lo, d, false, .15});
      definition.regions.push_back({hi, d, true, .15});
    }
    AMREX_ALWAYS_ASSERT(
        SpongeDefinitionValid(definition, domain) &&
        SpongeFacesMatchBoundary(definition, cases[0].boundary));
    auto layout = BuildSpongeLayout(layouts[0].boxes, definition);
    auto field = std::make_shared<amrex::MultiFab>(
        layout.boxes, layout.Mapping(layouts[0].mapping), 1, 0);
    for (amrex::MFIter it(*field, false); it.isValid(); ++it) {
      Host<double> beta;
      beta.reserve(it.validbox().numPts());
      for (amrex::BoxIterator pos(it.validbox()); pos.ok(); ++pos)
        beta.push_back(
            SpongeStrengthAt(definition, pos()[0], pos()[1], pos()[2]));
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, beta.begin(), beta.end(),
                       (*field)[it].dataPtr());
    }
    cases[0].sponge_strength = field;
    cases[0].sponge_reference = SpongeReferenceState{1., {.04, 0., 0.}};
  }
  return std::make_unique<FixedHierarchyDriver>(
      params, physics, std::move(cases), std::move(geometry),
      std::move(layouts));
}

class Bridge final : public PopulationStepCorrection {
public:
  struct Rim {
    IV pos;
    int site, begin, end, mask;
  };
  struct Pair {
    int q, k, inner;
  };
  Flow& flow;
  double spin;
  Phase phase;
  int step = 0;
  Device<Rim> rim;
  Device<Pair> pairs;
  Device<Column> total;
  Device<double> volumes;
  std::function<void(int)> advance;
  std::function<void(int)> record;

  Bridge(Layout const& plan, Flow& f, double s, Phase ph)
      : flow(f), spin(s), phase(ph) {
    Host<Rim> shell;
    Host<Pair> links;
    Host<double> volume;
    auto const box = core();
    for (int i = 0; i < int(plan.nodes.size()); ++i) {
      auto const& n = plan.nodes[i];
      volume.push_back(n.volume);
      auto const p = location(plan.grid, n.index);
      if (box.contains(p))
        continue;
      int const start = links.size();
      int mask = 0;
      for (int q = 1; q < 19; ++q) {
        int k = permute(q);
        auto target = p + IV(d3::cx[k], d3::cy[k], d3::cz[k]);
        if (!box.contains(target))
          continue;
        int j = plan.find(plan.grid.move(n.index, q), 0);
        AMREX_ALWAYS_ASSERT(j >= 0 && plan.nodes[j].band == -1 &&
                            plan.nodes[j].volume == 1 &&
                            location(plan.grid, plan.nodes[j].index) == target);
        links.push_back({q, k, j});
        mask |= 1 << k;
      }
      if (mask)
        shell.push_back({p, i, start, int(links.size()), mask});
    }
    pairs = upload(links);
    rim = upload(shell);
    total = upload(Host<Column>(shell.size(), Column{}));
    volumes = upload(volume);
    std::cout << "PG_OPEN_LINKS " << shell.size() << " " << links.size()
              << std::endl;
  }
  bool RequiresSpongeFreeLevel() const override { return true; }

  template <class Policy>
  void gather(amrex::Array4<Population const> data,
              PhysicalPopulationReader reader, Policy policy, bool even) {
    auto ex = flow.exchange(step * spin, spin, Scatter::S2, phase, 1);
    auto const* rows = rim.data();
    auto const* links = pairs.data();
    auto* sums = total.data();
    amrex::ParallelFor(int(rim.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
      constexpr auto opp = d3::opposite;
      auto const row = rows[i];
      auto const p = row.pos;
      double f[19];
      reader.ReadPostCollisionCell<false>(data, 0, p[0], p[1], p[2], policy, f,
                                          row.mask);
      auto const pos = ex.grid.centre(ex.nodes[row.site].index);
      Column flux{};
      for (int t = row.begin; t < row.end; ++t) {
        auto const a = links[t];
        double incoming = f[a.k] - weight(a.q);
        double outgoing = ex.outgoing[ex.slot(a.inner, opp[a.q], !even)];
        ex.outgoing[ex.slot(row.site, a.q, !even)] = incoming;
        flux.add(incoming, column(ex.poseAt[0].before, pos, a.q));
        flux.add(-outgoing, column(ex.poseAt[0].before, pos, opp[a.q]));
      }
      sums[i].add(1, flux);
    });
  }
  void Prepare(DistributionFab const& state,
               PhysicalPopulationReader const& reader, double tau,
               bool even) override {
    AMREX_ALWAYS_ASSERT(even == (step % 2 == 0) && state.local_size() == 1 &&
                        state.boxArray()[0].contains(amrex::grow(core(), 2)) &&
                        std::abs(tau - flow.model.tau) < 1.e-14 &&
                        !reader.HasBodyForce());
    reader.WithRelaxation(tau, [&](auto policy) {
      gather(state.const_arrays()[0], reader, policy, even);
    });
    advance(step);
    amrex::Gpu::streamSynchronize();
  }
  void Apply(DistributionFab& next, bool even) override {
    auto const dst = next.arrays()[0];
    auto ex = flow.exchange(step * spin, spin, Scatter::S2, phase, 1);
    auto const* rows = rim.data();
    auto const* links = pairs.data();
    // The old outbound AA slot survives because its receiver is a rim
    // site. Replace only incoming physical slots of the exterior. The
    // opposite link terminates in the inactive production copy.
    amrex::ParallelFor(int(rim.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
      constexpr auto opp = d3::opposite, cx = d3::cx, cy = d3::cy, cz = d3::cz;
      auto row = rows[i];
      for (int t = row.begin; t < row.end; ++t) {
        auto a = links[t];
        int k = a.k;
        IV inside = row.pos + IV(cx[k], cy[k], cz[k]);
        double w = weight(k);
        double v = ex.outgoing[ex.slot(a.inner, opp[a.q], !even)];
        dst(even ? inside : row.pos, even ? k : opp[k]) =
            EncodePopulation(w + v, w);
        double eq = EquilibriumFromProjection(w, cx[k] * .04, 1., .04, 0., 0.);
        dst(even ? row.pos : inside, even ? opp[k] : k) =
            EncodePopulation(eq, w);
      }
    });
    amrex::Gpu::streamSynchronize();
    record(++step);
  }
  Column flux() const {
    Host<Column> host(total.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, total.begin(), total.end(),
                     host.begin());
    Column s{};
    for (auto const& h : host)
      s.add(1, h);
    return s;
  }
};

// Null experiment on coincident, stationary lattices only. Keep the two
// sets of AA slots and the IBM owner. Transport the same full-cell value
// through both fractions of a split voxel instead of applying a surface law.
using Incoming = amrex::GpuArray<double, 19>;
inline void coincidentStep(Flow& flow, int step, Device<Incoming>& buffer) {
  auto ex = flow.exchange(0, 0, Scatter::S2, Phase::Midpoint, 1);
  ex.reversed = step % 2;
  auto* values = buffer.data();
  // Snapshot the band before either AA writer can reuse a source slot.
  amrex::ParallelFor(int(buffer.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
    constexpr auto opp = d3::opposite;
    auto n = ex.nodes[ex.rows[i].site];
    for (int q = 0; q < 19; ++q) {
      int src = ex.grid.move(n.index, opp[q]);
      int a = ex.lookup[src], b = ex.lookup[ex.stride + src];
      if (a < 0 && b < 0) {
        amrex::Gpu::Atomic::CAS(ex.failure, 0, 10);
        values[i][q] = 0;
        continue;
      }
      auto v = ex.outgoing[ex.slot(a >= 0 ? a : b, q, ex.reversed)];
      if (a >= 0 && b >= 0 && v != ex.outgoing[ex.slot(b, q, ex.reversed)])
        amrex::Gpu::Atomic::CAS(ex.failure, 0, 11);
      values[i][q] = v;
    }
  });
  amrex::ParallelFor(
      ex.count, [=] AMREX_GPU_DEVICE(int i) noexcept { ex.full<true>(i); });
  amrex::ParallelFor(int(buffer.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
    int id = ex.rows[i].site;
    auto n = ex.nodes[id];
    auto p = ex.poseAt[n.side].after;
    auto pos = ex.grid.centre(n.index);
    State u{};
    Stress a2{};
    double f[19];
#pragma unroll
    for (int q = 0; q < 19; ++q) {
      double v = values[i][q];
      f[q] = v;
      receive(a2, q, v);
      auto m = column(p, pos, q);
      u = u + State{v, v * m.a[1], v * m.a[2], v * m.a[3]};
    }
    ex.next[id] = u;
    ex.finishAA(id, f, 1., p, pos, ex.relax(id, pos, p, a2, 1.));
    if (!(u.r > -.5 && u.norm() < .5))
      amrex::Gpu::Atomic::CAS(ex.failure, 0, 5);
  });
}

// Fixed, coincident geometry only. Route the actual swept fragments
// directly to the opposite cell, retaining the ordinary cut-cell gradients.
inline void directStep(Flow& flow, int step) {
  auto ex = flow.exchange(0, 0, Scatter::S2, Phase::Midpoint, 1);
  ex.reversed = step % 2;
  ex.tick = step + 1;
  amrex::ParallelFor(
      int(flow.rows.size()),
      [=] AMREX_GPU_DEVICE(int i) noexcept { ex.differentiate(i); });
  amrex::ParallelFor(
      int(flow.beams.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
        constexpr auto opp = d3::opposite;
        auto b = ex.beams[i];
        for (int k = b.first; k < b.end; ++k) {
          Column unused{};
          auto e = ex.fragments[k];
          ex.raw[k].amount[0] = ex.gather(unused, e, 1, b.q, b.q);
          ex.raw[k].amount[1] = ex.gather(unused, e, 0, opp[b.q], b.q);
        }
      });
  amrex::ParallelFor(
      ex.count, [=] AMREX_GPU_DEVICE(int i) noexcept { ex.full<true>(i); });
  amrex::ParallelFor(int(flow.rows.size()),
                     [=] AMREX_GPU_DEVICE(int i) noexcept {
                       ex.stream<true>(ex.rows[i].site);
                     });
}

// Both sides of this stationary, zero-phase fixture own the very same
// swept fragment. The stationary short chord is already in the direct
// volume. Pair the two actual half-ranges without a second chord or edge
// flux. The trace control keeps the original prediction for comparison.
inline void alignedStep(Flow& flow, int step, bool predicted) {
  AMREX_ALWAYS_ASSERT(flow.owner < 0 && !flow.peer && flow.incidentCylinder &&
                      !flow.incident.empty() && !flow.aa.empty() &&
                      flow.taps.empty() && !flow.capped && !flow.mix);
  auto ex = flow.exchange(0, 0, Scatter::S2, Phase::Midpoint, 1);
  ex.reversed = step % 2;
  ex.tick = step + 1;
  flow.traces(ex);
  int const sides = int(flow.jets.size());
  if (predicted) {
    // Produce exactly the old pre-balance packets. Rebuild the constraint
    // below from the local incident and emitted amounts alone.
    flow.passAndRidge(ex);
    amrex::ParallelFor(sides,
                       [=] AMREX_GPU_DEVICE(int i) noexcept { ex.collide(i); });
  }
  amrex::ParallelFor(sides, [=] AMREX_GPU_DEVICE(int id) noexcept {
    int const side = id % 2;
    constexpr auto opp = d3::opposite;
    auto const patch = ex.patches[id / 2];
    System sys{};
    if (!predicted)
      sys.flux = ex.systems[id].flux;
    for (int j = patch.first; j < patch.end; ++j) {
      auto const b = ex.beams[j];
      int const r = side ? opp[b.q] : b.q;
      for (int k = b.first; k < b.end; ++k) {
        auto const e = ex.fragments[k];
        auto& v = ex.raw[k].amount[side];
        if (predicted) {
          ex.gather(sys.flux, e, side, opp[r], b.q);
        } else {
          Column unused{};
          v = ex.gather(unused, e, 1 - side, r, b.q);
        }
        auto const pos =
            ex.grid.centre(ex.nodes[side ? e.inner : e.outer].index);
        auto const out = column(ex.poseAt[side].after, pos, r);
        sys.flux.add(-v, out);
        sys.accumulate(out, e.volume * weight(r));
      }
    }
    ex.systems[id] = sys;
  });
  auto* err = flow.worst.dataPtr();
  auto* check = flow.readback.dataPtr();
  int const faces = int(flow.patches.size());
  amrex::ParallelFor(faces, [=] AMREX_GPU_DEVICE(int i) noexcept {
    if (!predicted) {
      // The two incident fluxes must cancel before the constraint solve.
      double const raw =
          defect(ex.systems[2 * i], ex.systems[2 * i + 1], Column{});
      if (!(raw < 1.e-12))
        amrex::Gpu::Atomic::CAS(ex.failure, 0, 16);
      amrex::Gpu::Atomic::Max(err, raw);
    }
    ex.balance(i, err);
  });
  amrex::ParallelFor(
      sides, [=] AMREX_GPU_DEVICE(int i) noexcept { ex.realize(i, check); });
  amrex::ParallelFor(
      faces, [=] AMREX_GPU_DEVICE(int i) noexcept { ex.checkPair(i, check); });
  amrex::ParallelFor(
      ex.count, [=] AMREX_GPU_DEVICE(int i) noexcept { ex.full<true>(i); });
  amrex::ParallelFor(int(flow.rows.size()),
                     [=] AMREX_GPU_DEVICE(int i) noexcept {
                       ex.stream<true>(ex.rows[i].site);
                     });
}

AMREX_GPU_HOST_DEVICE inline double envelope(Vec r) {
  double x = r.x - .5, y = r.y - 11.5, z = r.z - .5;
  double a = amrex::max(0., 1. - (x * x + y * y + z * z) / 16.);
  return a * a * a * a;
}
inline void seedVortex(Layout const& plan, Host<State>& state, bool paired) {
  int count = 0;
  double energy = 0;
  for (int i = 0; i < int(plan.nodes.size()); ++i) {
    auto const n = plan.nodes[i];
    auto r = plan.grid.centre(n.index);
    auto y = r, z = r;
    y.y += 1;
    z.z += 1;
    double dy = envelope(y), dz = envelope(z);
    y.y -= 2;
    z.z -= 2;
    dy = .008 * (dy - envelope(y));
    dz = .008 * (dz - envelope(z));
    if (dy || dz || envelope(r)) {
      AMREX_ALWAYS_ASSERT(n.volume == 1 && n.band == -1 &&
                          n.side == int(paired));
      state[i].y -= dz;
      state[i].z += dy;
      energy += dy * dy + dz * dz;
      ++count;
    }
  }
  AMREX_ALWAYS_ASSERT(energy > 0);
  std::cout << "PG_VORTEX " << count << " " << energy << std::endl;
}
inline void seedStress(Exchange ex, int sign) {
  std::cout << "PG_SHEAR " << sign << std::endl;
  amrex::ParallelFor(ex.count, [=] AMREX_GPU_DEVICE(int i) noexcept {
    auto n = ex.nodes[i];
    auto r = ex.grid.centre(n.index);
    Stress k{};
    k.xy = sign * 2.e-5 * envelope(r);
    if (!k.xy)
      return;
    Stress measured{};
    State low{};
    auto p = ex.poseAt[n.side].before;
    constexpr auto cx = d3::cx, cy = d3::cy, cz = d3::cz;
    for (int q = 0; q < 19; ++q) {
      auto& v = ex.outgoing[ex.slot(i, q, false)];
      v += k.population(q);
      double h = v - population(ex.old[i], r, p, q);
      low = low + State{h, h * cx[q], h * cy[q], h * cz[q]};
      receive(measured, q, h);
    }
    measured.add(-1, k);
    if (!(low.norm() < 1.e-14 && magnitude(measured) < 1.e-14))
      amrex::Gpu::Atomic::CAS(ex.failure, 0, 15);
    if (n.stress >= 0)
      ex.outK[n.stress] = k;
  });
}

// Common stationary samples. The transverse velocity sees the vortex,
// axial momentum and post-collision xy stress see the independent packet.
class Section {
  amrex::Gpu::DeviceScalar<amrex::GpuArray<double, 12>> values{
      amrex::GpuArray<double, 12>{}};
  amrex::GpuArray<int, 3> ids{};

public:
  Section(Layout const& plan, Exchange ex) {
    for (int j = 0; j < 3; ++j) {
      int i = plan.find(plan.grid.cell(0, 20 + 4 * j, 0), 0);
      AMREX_ALWAYS_ASSERT(i >= 0 && plan.nodes[i].band == -1 &&
                          plan.nodes[i].volume == 1);
      ids[j] = i;
    }
    record(ex, 0);
  }
  void record(Exchange ex, int t) {
    auto indices = ids;
    auto* out = values.dataPtr();
    amrex::ParallelFor(3, [=] AMREX_GPU_DEVICE(int j) noexcept {
      int i = indices[j];
      auto u = ex.old[i];
      auto r = ex.grid.centre(ex.nodes[i].index);
      Stress k{};
      for (int q = 0; q < 19; ++q)
        receive(k, q,
                ex.outgoing[ex.slot(i, q, t % 2)] -
                    population(u, r, ex.poseAt[0].before, q));
      (*out)[4 * j] = u.z / (1 + u.r);
      (*out)[4 * j + 1] = u.x;
      (*out)[4 * j + 2] = k.xy;
      (*out)[4 * j + 3] = u.r / 3.;
    });
    auto data = values.dataValue();
    std::cout << "PG_SECTION " << t;
    for (double v : data) {
      AMREX_ALWAYS_ASSERT(std::isfinite(v));
      std::cout << " " << v;
    }
    std::cout << '\n';
  }
};

using Sample = amrex::GpuTuple<double, double, double, double, double, double>;
AMREX_GPU_DEVICE inline Sample sample(double rho, double f, double speed2,
                                      double angular, double volume, int region,
                                      int id) {
  if (!(rho > 0 && f > 0 && speed2 >= 0 && speed2 < 1.e6 &&
        amrex::Math::isfinite(rho)))
    return {0., 0., 0., 0., 1., 0.};
  double ma = std::sqrt(3 * speed2);
  // Quantize only the location key. Test the separate FP64 maximum.
  double key = std::floor(amrex::min(1., ma) * 1.e8) * 16777216. +
               region * 2097152. + id;
  return {rho * volume, angular * volume, rho, f, ma, key};
}

// Predict the angular momentum of all postcollision links that
// leave the domain or land on a boundary cell. The next observed
// surface sum minus that prediction includes both open crossings
// and replacement of known links, counting edges and corners once.
struct Angular {
  bool sponge;
  double predicted = 0, source = 0, net = 0, absorbed = 0, initial = 0;
  template <class Policy>
  void update(LBM3D const& outer, Policy policy, double momentum) {
    using namespace amrex;
    auto reader = outer.MakePhysicalPopulationReader();
    auto field = outer.DistributionState().const_arrays()[0];
    auto domain = outer.DomainGeometry().Domain();
    auto interior = amrex::grow(domain, -1);
    auto bulk = amrex::grow(domain, -2);
    double tau = outer.RelaxationTime();
    bool active = sponge;
    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpSum> op;
    ReduceData<double, double, double> data(op);
    op.eval(
        domain, data,
        [=] AMREX_GPU_DEVICE(
            int i, int j, int k) noexcept -> GpuTuple<double, double, double> {
          constexpr auto cx = d3::cx, cy = d3::cy, cz = d3::cz;
          IV pos(i, j, k);
          double beta = 0;
          if (active) {
            double sq = 0;
            for (int a = 0; a < 3; ++a) {
              int depth = amrex::min(pos[a], domain.bigEnd(a) - pos[a]);
              double x = amrex::max(0, 12 - depth) / 12.;
              double value = .15 * x * x;
              sq += value * value;
            }
            beta = amrex::min(.15, std::sqrt(sq));
          }
          if (!beta && bulk.contains(pos))
            return {0., 0., 0.};
          double f[19];
          reader.ReadCell(field, i, j, k, f);
          auto m = reader.MomentsFrom(f, 0, i, j, k);
          double x = 2 * i + 1 - 96, y = 2 * j + 1 - 96;
          double l = m.rho * (x * m.uy - y * m.ux);
          EquilibriumSponge ref{1., .04, 0., 0.};
          double sourceL = 0, out = 0;
          if (beta) {
            auto u = ref.CorrectedMoments(m, beta);
            double star = u.rho * (x * u.uy - y * u.ux);
            sourceL = (star - l) / tau + beta * (-y * .04 - star);
          }
          if (!bulk.contains(pos)) {
            double next[19];
            if (beta) {
              CellCollision<false, true> collision(
                  f, cx.data(), cy.data(), cz.data(), MolecularRelaxation{tau},
                  {}, ref, beta);
              for (int q = 0; q < 19; ++q)
                next[q] = collision.PopulationAfterCollision(
                    f[q], weight(q), cx[q], cy[q], cz[q], q);
            } else
              reader.ReadPostCollisionCell<false>(field, 0, i, j, k, policy,
                                                  next);
            for (int q = 0; q < 19; ++q)
              if (!interior.contains(IV(i + cx[q], j + cy[q], k + cz[q])))
                out += (x * cy[q] - y * cx[q]) *
                       DecodePopulation(EncodePopulation(next[q], weight(q)),
                                        weight(q));
          }
          return {interior.contains(pos) ? 0. : 8 * l, 8 * out, 8 * sourceL};
        });
    auto v = data.value();
    if (outer.Step()) {
      net += amrex::get<0>(v) - predicted;
      absorbed += source;
    } else
      initial = momentum;
    predicted = amrex::get<1>(v);
    source = amrex::get<2>(v);
    std::cout << "PG_OPEN_ANGULAR " << 2 * outer.Step() << " "
              << momentum - initial << " " << net << " " << absorbed << " "
              << momentum - initial - net - absorbed << '\n';
  }
};

class Audit {
  Angular angular;
  Bridge& b;
  double previous = 0, first = 0;

public:
  Audit(Bridge& bridge, bool sponge) : angular{sponge}, b(bridge) {}
  void operator()(FixedHierarchyDriver const& driver) {
    auto const& outer = driver.Level(0);
    int t = b.step;
    AMREX_ALWAYS_ASSERT(t == 2 * outer.Step() && driver.Level(1).Step() == t);
    if (!t)
      outer.BeginOpenMass();
    using namespace amrex;
    ReduceOps<ReduceOpSum, ReduceOpSum, ReduceOpMin, ReduceOpMin, ReduceOpMax,
              ReduceOpMax>
        op;
    ReduceData<double, double, double, double, double, double> data(op);
    for (int level = 0; level < 2; ++level) {
      auto const& solver = driver.Level(level);
      auto reader = solver.MakePhysicalPopulationReader();
      auto const field = solver.DistributionState().const_arrays()[0];
      auto box = solver.DistributionState().boxArray()[0];
      auto const skip = level ? core() : driver.CoveredRegions()[0][0];
      double dx = level ? 1. : 2.;
      op.eval(box, data,
              [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept -> Sample {
                if (skip.contains(IV(i, j, k)))
                  return {0., 0., 1.e30, 1.e30, 0., 0.};
                double f[19];
                reader.ReadCell(field, i, j, k, f);
                double low = 1.;
                for (double x : f)
                  low = x > 0 ? amrex::min(low, x) : 0.;
                auto m = reader.MomentsFrom(f, 0, i, j, k);
                double l = m.rho * (((i + .5) * dx - 96) * m.uy -
                                    ((j + .5) * dx - 96) * m.ux);
                return sample(m.rho, low,
                              m.ux * m.ux + m.uy * m.uy + m.uz * m.uz, l,
                              dx * dx * dx, level, int(box.index(IV(i, j, k))));
              });
    }
    auto ex = b.flow.exchange(t * b.spin, b.spin, Scatter::S2, b.phase, 1);
    auto const* volumes = b.volumes.data();
    op.eval(ex.count, data, [=] AMREX_GPU_DEVICE(int i) noexcept -> Sample {
      if (!volumes[i])
        return {0., 0., 1.e30, 1.e30, 0., 0.};
      auto n = ex.nodes[i];
      auto x = ex.grid.centre(n.index);
      auto p = ex.poseAt[n.side].before;
      auto r = p.rotate({x.y, x.z});
      auto u = ex.old[i];
      double rho = 1. + u.r;
      double low = 1.;
      auto ref = native({}, x, p);
      for (int q = 0; q < 19; ++q) {
        double f =
            ex.outgoing[ex.slot(i, q, t % 2)] + post(ref, {x.y, x.z}, p, q);
        low = f > 0 ? amrex::min(low, f) : 0.;
      }
      return sample(rho, low, (u.x * u.x + u.y * u.y + u.z * u.z) / (rho * rho),
                    r.y * u.z - r.z * u.y, volumes[i], 2 + n.side, n.index);
    });
    auto v = data.value();
    outer.MakePhysicalPopulationReader().WithRelaxation(
        outer.RelaxationTime(),
        [&](auto policy) { angular.update(outer, policy, amrex::get<1>(v)); });
    double mass = amrex::get<0>(v);
    auto f = t ? outer.TakeOpenMass() : OpenMassTotals{};
    if (!t)
      first = previous = mass;
    double err =
        (mass - previous - f.incoming + f.outgoing - f.replacement - f.sponge) /
        first;
    previous = mass;
    int key = static_cast<long long>(amrex::get<5>(v)) % 16777216;
    int region = key / 2097152, idx = key % 2097152;
    double X, Y, Z;
    if (region < 2) {
      auto box = driver.Level(region).DistributionState().boxArray()[0];
      auto a = box.atOffset(idx);
      double dx = region ? 1. : 2.;
      X = (a[0] + .5) * dx - 96;
      Y = (a[1] + .5) * dx - 96;
      Z = (a[2] + .5) * dx - 96;
    } else {
      auto r = ex.grid.centre(idx);
      auto rot = ex.poseAt[region - 2].before.rotate({r.y, r.z});
      X = rot.y;
      Y = rot.z;
      Z = r.x;
    }
    std::cout << "PG_OPEN_FLUX " << t << " " << f.incoming << " " << f.outgoing
              << " " << f.replacement << " " << f.sponge << '\n';
    std::cout << "PG_OPEN_METRIC " << t << " " << mass << " " << err << " "
              << amrex::get<2>(v) << " " << amrex::get<3>(v) << " "
              << amrex::get<4>(v) << " " << region << " " << X << " " << Y
              << " " << Z << " " << amrex::get<1>(v) << '\n';
    AMREX_ALWAYS_ASSERT(std::abs(err) < 1.e-9 && amrex::get<2>(v) > 0 &&
                        amrex::get<3>(v) > 0 && amrex::get<4>(v) < .3 &&
                        b.flow.failure.dataValue() == 0);
  }
};
} // namespace lbm3d::sliding::pgram::open_sphere
#endif
