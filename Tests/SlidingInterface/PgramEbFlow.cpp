// Single-level transport check using the production V25 EB2 package.
// Geometry is fixed in its native frame. The optional linear wall law
// is an independent rotation diagnostic, never inferred from metadata.
#include "PgramOpen.H"
#include "Pgram3D.H"
#include <EbPackage.H>
#include <SurfelPackage.H>
#include <ReflectedPopulationGpu.H>
#include <ReflectedTargetRoutes.H>
#include <ReflectedTargetRows.H>
#include <AMReX.H>
#include <AMReX_ParmParse.H>
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <set>
#include <tuple>

namespace {
using namespace lbm3d::sliding::pgram;
using lbm3d::sliding::pose;
namespace ibm = lbm3d::ibm;
namespace d3 = lbm3d::d3q19;
using Cell = lbm3d::case_io::CellIndex;
using Load = amrex::GpuArray<double, 9>;

// The two frames share the same physical (target,q) routing table on one
// rank. Compute the actual AA address from the step, not the IBM slot.
struct Link {
  int source, target, q, first, end;
  double departure, arrival, implicit;
};

// A reversal changes the sign of the velocity, not the line of flight.
// Compare all three moments using the incoming q and a common origin.
// These fixtures have unit spacing and no IBM route crosses a periodic seam.
void checkWallArms(lbm3d::case_io::EbBlock const& block) {
  int paths = 0, odd = 0;
  double worst = 0.;
  for (auto const& cell : block.sources) {
    for (int q = 1; q < 19; ++q) {
      auto const& dir = cell.directions[q];
      if (dir.routes.empty())
        continue;
      double const y = d3::cz[q], z = -d3::cy[q];
      auto arm = [=](auto const& m) {
        return y * (m.first_moment[1] - .5 * m.volume) +
               z * (m.first_moment[2] - .5 * m.volume);
      };
      double lower = 0.;
      for (auto const& r : dir.routes) {
        double const v = r.departure.volume;
        AMREX_ALWAYS_ASSERT(v > 0.);
        double const shift = y * (r.target[1] - cell.source[1]) +
                             z * (r.target[2] - cell.source[2]);
        double const first = arm(r.departure);
        auto compare = [&](double other) {
          double const error = std::abs(first - other);
          double const tol = 128 * std::numeric_limits<double>::epsilon() * v;
          AMREX_ALWAYS_ASSERT(error <= tol);
          worst = std::max(worst, error);
        };
        compare(arm(r.arrival) + shift * r.arrival.volume);
        if (r.reflections)
          compare(arm(r.first_contact));
        ++paths;
        if (r.reflections % 2) {
          ++odd;
          lower += first * first / v;
        }
      }
      // For the centred lever l, sum(V * mean(l)^2) <= integral(l^2)
      // <= V * max(l^2). Work locally to avoid subtracting large torques.
      auto const& h = dir.impulse_second;
      auto const& m = dir.impulse_support;
      double const c = .5 * (y + z);
      double const second = y * y * h[3] + 2 * y * z * h[4] + z * z * h[5] -
                            c * (2 * arm(m) + c * m.volume);
      double const bound = .5 * (std::abs(y) + std::abs(z));
      double const tol = 128 * std::numeric_limits<double>::epsilon() *
                         (dir.routes.size() + 1) * m.volume;
      AMREX_ALWAYS_ASSERT(lower <= second + tol &&
                          second <= bound * bound * m.volume + tol);
    }
  }
  AMREX_ALWAYS_ASSERT(paths > 0 && odd > 0);
  std::cout << "PG_EB_ARMS " << paths << " " << odd << " " << worst
            << std::endl;
}

// Diagnostic only. Linear moving bounce-back with reference density one.
// Along a straight segment L=(r cross c)_x is constant. Each reversal changes
// its sign, so even returns cancel and odd returns contribute -6*w*omega*L.
// These are moments of the departure volume, not of the target voxel.
struct WallShift {
  std::array<double, 3> centre;
  Device<double> delta, adjusted;
  ibm::ReflectedBodyLoad add{};
  void define(Host<lbm3d::case_io::TransportSourceData> const& sources,
              std::vector<ibm::ReflectedTargetRoute> const& routes,
              double omega) {
    if (!omega)
      return;
    using Key = std::tuple<Cell, int, Cell, int>;
    std::map<Key, double> amounts;
    double total = 0., mag = 0.;
    for (auto const& s : sources) {
      int const q = s.incoming_direction;
      double const y = d3::cz[q], z = -d3::cy[q];
      double const l = y * (s.source_cell[1] - centre[1]) +
                       z * (s.source_cell[2] - centre[2]);
      double const scale = -6. * lbm3d::sliding::weight(q) * omega;
      auto integral = [=](auto const& m) {
        return l * m.volume + y * m.first_moment[1] + z * m.first_moment[2];
      };
      double check = 0.;
      for (auto const& r : s.targets) {
        if (r.outgoing_direction == q)
          continue;
        AMREX_ALWAYS_ASSERT(r.outgoing_direction == d3::opposite[q]);
        double const d = scale * integral(r.moment);
        amounts[{s.source_cell, q, r.target_cell, r.outgoing_direction}] += d;
        check += d;
      }
      double const a = scale * integral(s.hit);
      AMREX_ALWAYS_ASSERT(std::abs(check - a) < 1.e-14);
      add.impulse[0] += a * d3::cx[q];
      add.impulse[1] += a * d3::cy[q];
      add.impulse[2] += a * d3::cz[q];
      auto const& h = s.hit_second_moment;
      // The momentum increment of the body is c*delta. Its axial
      // moment needs the integral of L^2, not the squared mean.
      add.torque_impulse[0] +=
          scale * (l * (2 * integral(s.hit) - l * s.hit.volume) + y * y * h[3] +
                   2 * y * z * h[4] + z * z * h[5]);
    }
    Host<double> d(routes.size(), 0.);
    for (std::size_t i = 0; i < routes.size(); ++i) {
      auto const& r = routes[i];
      if (r.outgoing_direction == r.incoming_direction)
        continue;
      auto it = amounts.find({r.source_cell, r.incoming_direction,
                              r.target_cell, r.outgoing_direction});
      AMREX_ALWAYS_ASSERT(it != amounts.end());
      d[i] = it->second;
      amounts.erase(it);
      total += d[i];
      mag += std::abs(d[i]);
    }
    std::cout << "PG_EB_LINEAR " << omega << " " << d.size() << " " << total
              << " " << mag << " " << add.torque_impulse[0] << std::endl;
    AMREX_ALWAYS_ASSERT(amounts.empty() && mag > 0. &&
                        std::abs(total) < 1.e-12 * mag &&
                        omega * add.torque_impulse[0] < 0.);
    delta = upload(d);
    adjusted = workspace<double>(d.size());
  }

  // Manufacture linear populations on the actual fluid centroids. Their
  // difference tests the odd-return mass. The force on a static reflector
  // carries 2c, so half the torque difference tests the wall increment.
  void replay(ibm::ReflectedPopulationGpu& engine,
              amrex::Geometry const& geometry, Layout const& layout,
              Host<int> const& ids,
              Device<ibm::PostCollisionCellValues>& values, double omega,
              bool diagnose) const {
    Host<ibm::PostCollisionCellValues> probe(ids.size());
    Host<double> plus(delta.size()), minus(delta.size()),
        expected(delta.size());
    double torque = 0.;
    for (int sign : {1, -1}) {
      for (std::size_t k = 0; k < ids.size(); ++k) {
        auto const p = layout.nodes[ids[k]].position;
        for (int q = 0; q < 19; ++q) {
          double const l = p.y * d3::cz[q] - p.z * d3::cy[q];
          probe[k].populations[q] =
              lbm3d::sliding::weight(q) * (1. + sign * 3. * omega * l);
        }
      }
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, probe.begin(), probe.end(),
                       values.begin());
      auto const& masses = engine.ComputeDevice(values);
      AMREX_ALWAYS_ASSERT(masses.size() == delta.size());
      amrex::Gpu::copy(amrex::Gpu::deviceToHost, masses.begin(), masses.end(),
                       (sign > 0 ? plus : minus).begin());
      torque -=
          .5 * sign * engine.ReduceBodyLoad(geometry, centre).torque_impulse[0];
    }
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, delta.begin(), delta.end(),
                     expected.begin());
    double total = 0., error = 0.;
    auto const& keys = engine.Routes();
    for (std::size_t i = 0; i < keys.size(); ++i) {
      if (keys[i].incoming_direction == keys[i].outgoing_direction)
        continue;
      double const diff = std::abs((minus[i] - plus[i]) - expected[i]);
      AMREX_ALWAYS_ASSERT(std::isfinite(diff));
      total += std::abs(expected[i]);
      error += diff;
    }
    double const relative = std::abs(torque / add.torque_impulse[0] - 1.);
    std::cout << "PG_EB_REPLAY " << torque << " " << relative << " "
              << error / total << std::endl;
    AMREX_ALWAYS_ASSERT(relative < 1.e-12 && error < 1.e-12 * total);
    if (!diagnose)
      return;
    // Re-evaluate the first co-rotating collision on exactly the same IBM
    // paths. The actual time integrator overwrites all samples afterwards.
    const auto p = pose(omega, 0., true);
    auto torqueOf = [&](auto populationAt, bool centroid) {
      for (std::size_t k = 0; k < ids.size(); ++k) {
        auto const n = layout.nodes[ids[k]];
        auto const r = centroid ? n.position : layout.grid.centre(n.index);
        for (int q = 0; q < 19; ++q)
          probe[k].populations[q] = populationAt(r, q);
      }
      amrex::Gpu::copy(amrex::Gpu::hostToDevice, probe.begin(), probe.end(),
                       values.begin());
      engine.ComputeDevice(values);
      return engine.ReduceBodyLoad(geometry, centre).torque_impulse[0];
    };
    auto linear = [&](bool centroid) {
      auto probeSign = [&](int sign) {
        return torqueOf(
            [&](Vec r, int q) {
              double l = r.y * d3::cz[q] - r.z * d3::cy[q];
              return lbm3d::sliding::weight(q) *
                     (1. - sign * 3. * p.frameSpeed * l);
            },
            centroid);
      };
      return .5 * (probeSign(1) - probeSign(-1));
    };
    auto equilibrium = [&](double speed) {
      return torqueOf(
          [&](Vec r, int q) {
            auto u = native({0, 0, speed, 0}, r, p);
            return lbm3d::EquilibriumFromProjection(
                lbm3d::sliding::weight(q), d3::cy[q] * u.uy + d3::cz[q] * u.uz,
                u.rho, u.ux, u.uy, u.uz);
          },
          false);
    };
    auto full = [&](Vec r, int q) {
      return post(native({0, 0, .04, 0}, r, p), {r.y, r.z}, p, q);
    };
    double const exact = linear(true);
    AMREX_ALWAYS_ASSERT(std::abs(exact / add.torque_impulse[0] -
                                 p.frameSpeed / omega) < 1.e-12);
    std::cout << "PG_FRAME_WALL " << exact << " " << linear(false) << " "
              << equilibrium(0) << " " << equilibrium(.04) << " "
              << torqueOf(full, false) << " " << torqueOf(full, true)
              << std::endl;
  }
};

class Body {
  WallShift motion;
  std::unique_ptr<ibm::ReflectedPopulationGpu> engine;
  std::unique_ptr<ibm::ReflectedTargetRoutes> routes;
  amrex::Geometry geometry;
  Device<int> samples;
  Device<ibm::PostCollisionCellValues> values;
  Device<Link> links;
  Device<Load> integrated;
  using Arm = amrex::GpuArray<double, 2>;
  Device<Arm> arms, routeTorque;
  std::array<double, 4> body{};
  std::array<double, 2> inertial{};
  bool replayFrame = false;
  std::array<double, 3> replaySum{};

public:
  double fluid;
  Body(std::string const& file, lbm3d::LoadedCasePackage const& package,
       Layout& l, int side, int frameSteps, double wallSpin,
       std::string const& control)
      : fluid(l.grid.size()) {
    replayFrame = control == "budget";
    if (control == "empty" || control == "packet" || control == "direct") {
      std::cout << "PG_EMPTY " << package.files.StaticIdentity() << std::endl;
      return;
    }
    auto const grid = l.grid;
    auto const& boxes = lbm3d::LevelBoxes(package, 1);
    geometry = lbm3d::LevelGeometry(package, 1);
    auto const size = geometry.Domain().length();
    AMREX_ALWAYS_ASSERT(boxes.size() == 1 &&
                        geometry.Domain().smallEnd() == amrex::IntVect(0));
    auto& centre = motion.centre;
    for (int d = 0; d < 3; ++d) {
      AMREX_ALWAYS_ASSERT(geometry.ProbLo(d) == 0 && geometry.CellSize(d) == 1);
      centre[d] = .5 * size[d];
    }
    amrex::DistributionMapping mapping(boxes);
    auto cut = lbm3d::ReadRefinedFluidBoxes(file, package, 1, mapping);
    auto eb = lbm3d::ReadEbBlocks(file, package, mapping);
    AMREX_ALWAYS_ASSERT(cut.size() == 1 && eb.size() == 1 &&
                        cut[0].box_id == 0 && eb[0].box_id == 0);
    checkWallArms(eb.front());
    auto index = [&](Cell a) {
      AMREX_ALWAYS_ASSERT(boxes[0].contains(amrex::IntVect(a)));
      // Verify the causal margin for all source, gradient and target cells.
      if (frameSteps)
        for (int d = 1; d <= 2; ++d)
          AMREX_ALWAYS_ASSERT(a[d] >= frameSteps &&
                              a[d] < geometry.Domain().length(d) - frameSteps);
      int i = l.find(
          grid.cell(a[0] - size[0] / 2, a[1] - size[1] / 2, a[2] - size[2] / 2),
          side);
      AMREX_ALWAYS_ASSERT(i >= 0 && l.nodes[i].band < 0);
      return i;
    };
    int partial = 0, covered = 0;
    Host<unsigned char> assigned(l.nodes.size());
    for (auto const& c : cut[0].fluid_cells) {
      auto id = index(c.cell);
      auto& n = l.nodes[id];
      AMREX_ALWAYS_ASSERT(!assigned[id] && n.volume == 1 && c.volume >= 0 &&
                          c.volume <= 1);
      assigned[id] = 1;
      n.volume = c.volume;
      fluid -= 1. - n.volume;
      if (!n.volume) {
        n.band = Site::covered;
        ++covered;
      } else if (n.volume < 1) {
        ++partial;
        n.position = {c.centroid[0] - centre[0], c.centroid[1] - centre[1],
                      c.centroid[2] - centre[2]};
      }
    }
    for (auto t : l.stencil)
      AMREX_ALWAYS_ASSERT(l.nodes[t.site].volume > 0 &&
                          (!assigned[t.site] || l.nodes[t.site].volume == 1));
    double const radius = grid.ny / 8.;
    double const sphere = (4 * std::acos(-1.) / 3) * radius * radius * radius;
    AMREX_ALWAYS_ASSERT(partial > 0 && covered > 0 &&
                        std::abs((grid.size() - fluid) / sphere - 1) < .01);
    Host<lbm3d::case_io::TransportSourceData> sources;
    Host<lbm3d::case_io::GradientStencilData> gradients;
    ibm::detail::LocalReflectedSources local(std::move(eb), sources, gradients,
                                             boxes, mapping, geometry);
    std::set<Cell> used;
    for (auto const& s : sources)
      used.insert(s.source_cell);
    for (auto const& g : gradients) {
      used.insert(g.source_cell);
      for (auto const& n : g.neighbors)
        used.insert(n.cell);
    }
    Host<Cell> cells(used.begin(), used.end());
    Host<int> ids;
    for (auto const& c : cells) {
      int id = index(c);
      AMREX_ALWAYS_ASSERT(l.nodes[id].volume > 0);
      ids.push_back(id);
    }
    samples = upload(ids);
    values = workspace<ibm::PostCollisionCellValues>(ids.size());
    routes = std::make_unique<ibm::ReflectedTargetRoutes>(
        sources, boxes, mapping, geometry, true);
    ibm::ReflectedTargetRows rows(sources, cut, *routes, boxes, mapping,
                                  geometry, true);
    motion.define(sources, routes->SourceRoutes(), wallSpin);
    engine = std::make_unique<ibm::ReflectedPopulationGpu>(
        std::move(sources), std::move(gradients), cells);
    auto const& keys = engine->Routes();
    auto const& routing = routes->SourceRoutes();
    AMREX_ALWAYS_ASSERT(keys.size() == routing.size());
    Host<Arm> ledger;
    for (std::size_t i = 0; i < keys.size(); ++i) {
      auto const& a = keys[i];
      auto const& b = routing[i];
      AMREX_ALWAYS_ASSERT(a.source_cell == b.source_cell &&
                          a.incoming_direction == b.incoming_direction &&
                          a.target_cell == b.target_cell &&
                          a.outgoing_direction == b.outgoing_direction);
      int const q = a.incoming_direction, r = a.outgoing_direction;
      AMREX_ALWAYS_ASSERT(q == r || q == d3::opposite[r]);
      double const sy = a.source_cell[1] + .5 - centre[1];
      double const sz = a.source_cell[2] + .5 - centre[2];
      double const dy = a.target_cell[1] - a.source_cell[1];
      double const dz = a.target_cell[2] - a.source_cell[2];
      ledger.push_back(
          {sy * (d3::cz[q] - d3::cz[r]) - sz * (d3::cy[q] - d3::cy[r]),
           dy * d3::cz[r] - dz * d3::cy[r]});
    }
    if (wallSpin)
      motion.replay(*engine, geometry, l, ids, values, wallSpin,
                    control == "coincident");
    arms = upload(ledger);
    routeTorque = upload(Host<Arm>(ledger.size(), Arm{}));
    Host<Link> plan;
    Host<unsigned> written(l.nodes.size());
    for (auto const& row : rows.Rows()) {
      int j = index(row.target_cell), q = row.outgoing_direction;
      int i = l.find(grid.move(l.nodes[j].index, d3::opposite[q]), side);
      AMREX_ALWAYS_ASSERT(i >= 0 && l.nodes[i].band < 0 &&
                          !(written[j] & (1u << q)) &&
                          l.nodes[j].volume == row.target_volume);
      written[j] |= 1u << q;
      if (row.has_implicit_predecessor)
        AMREX_ALWAYS_ASSERT(index(row.implicit_predecessor_cell) == i);
      plan.push_back({i, j, q, row.first_route, row.end_route,
                      l.nodes[i].volume, row.target_volume,
                      row.has_implicit_predecessor ? row.implicit_volume : 0.});
    }
    // Include removed directions in the free-flight ledger. Solid slots
    // carry no physical mass but may still hold a fluid neighbour on odd steps.
    for (int i = 0; i < int(l.nodes.size()); ++i) {
      auto const& a = l.nodes[i];
      if (a.side != side || a.band >= 0)
        continue;
      for (int q = 1; q < 19; ++q) {
        int j = l.find(grid.move(a.index, q), side);
        if (j < 0 || l.nodes[j].band >= 0)
          continue;
        auto const& b = l.nodes[j];
        if (written[j] & (1u << q))
          continue;
        if (b.volume == 0 && a.volume > 0)
          plan.push_back({i, j, q, 0, 0, a.volume, 0., 0.});
        else
          AMREX_ALWAYS_ASSERT(a.volume == b.volume);
      }
    }
    links = upload(plan);
    integrated = upload(Host<Load>(plan.size(), Load{}));
    routes->ReleaseHostTargets();
    routes->ReleaseRouteRecords();
    engine->ReserveLoads();
    std::cout << "PG_EB " << package.files.StaticIdentity() << " "
              << grid.size() - fluid << " " << partial << " " << covered << " "
              << rows.Rows().size() << " " << plan.size() << " " << ids.size()
              << std::endl;
  }

  void prepare(Flow& flow, int step, double spin, Phase phase) {
    using namespace lbm3d::sliding;
    auto ex = flow.exchange(step * spin, spin, Scatter::S2, phase, 1);
    ex.reversed = step % 2;
    auto const* ids = samples.data();
    auto* input = values.data();
    // Same sampled state and orientation. Replay before the physical IBM
    // evaluation because the engine owns one set of route masses and loads.
    if (replayFrame) {
      auto const stationary = pose(0, step * spin, true);
      for (int mode = 0; mode < 3; ++mode) {
        amrex::ParallelFor(
            int(samples.size()), [=] AMREX_GPU_DEVICE(int k) noexcept {
              int i = ids[k];
              auto n = ex.nodes[i];
              auto r = ex.grid.centre(n.index);
              auto p = mode == 0 ? stationary : ex.poseAt[n.side].before;
              auto u = native(ex.old[i], r, p);
              auto ref = native({}, r, p);
              constexpr auto cx = d3::cx, cy = d3::cy, cz = d3::cz;
              Stress stress{};
              State low{};
              for (int q = 0; q < 19; ++q) {
                auto value = post(u, {r.y, r.z}, p, q);
                input[k].populations[q] = value;
                if (mode == 2) {
                  double h =
                      ex.emit(i, r, p, q) + post(ref, {r.y, r.z}, p, q) - value;
                  receive(stress, q, h);
                  low = low + State{h, h * cx[q], h * cy[q], h * cz[q]};
                }
              }
              if (mode == 2) {
                if (!(low.norm() < 1.e-12))
                  amrex::Gpu::Atomic::CAS(ex.failure, 0, 14);
                for (int q = 0; q < 19; ++q)
                  input[k].populations[q] += stress.population(q);
              }
            });
        engine->ComputeDevice(values);
        // Leave the constant moving-wall correction to the replay reader.
        replaySum[mode] +=
            engine->ReduceBodyLoad(geometry, motion.centre).torque_impulse[0];
      }
    }
    amrex::ParallelFor(
        int(samples.size()), [=] AMREX_GPU_DEVICE(int k) noexcept {
          int const i = ids[k];
          auto n = ex.nodes[i];
          auto x = ex.grid.centre(n.index);
          auto p = ex.poseAt[n.side].before;
          auto ref = native({}, x, p);
          for (int q = 0; q < 19; ++q)
            input[k].populations[q] =
                ex.emit(i, x, p, q) + post(ref, {x.y, x.z}, p, q);
        });
    auto const& mass = engine->ComputeDevice(values);
    auto const* delta = motion.delta.empty() ? nullptr : motion.delta.data();
    auto* corrected =
        motion.adjusted.empty() ? nullptr : motion.adjusted.data();
    // First take the impulse at the source centre. Moving the outgoing
    // momentum to its target centre subtracts the transverse displacement
    // moment. Straight implicit contributions have zero displacement moment.
    AMREX_ALWAYS_ASSERT(mass.size() == arms.size());
    auto const* w = arms.data();
    auto const* mroute = mass.data();
    auto* tm = routeTorque.data();
    amrex::ParallelFor(int(arms.size()), [=] AMREX_GPU_DEVICE(int i) noexcept {
      double const d = delta ? delta[i] : 0.;
      double const value = mroute[i] + d;
      if (corrected) {
        if (!(value >= 0.))
          amrex::Gpu::Atomic::CAS(ex.failure, 0, 9);
        corrected[i] = value;
      }
      // Momentum exchange uses the mean of the incoming and returning
      // masses times 2c. The displacement term uses only the return.
      tm[i][0] += w[i][0] * (mroute[i] + .5 * d);
      tm[i][1] += w[i][1] * value;
    });
    auto view = routes->RouteDevice(corrected ? motion.adjusted : mass);
    auto const* a = links.data();
    auto* sums = integrated.data();
    // Each (source,q) denotes exactly one ordinary free-flight slot.
    // All gradient reads have already completed. Implicit predecessors
    // read their own slot, so no snapshot of the full distribution is needed.
    amrex::ParallelFor(int(links.size()), [=] AMREX_GPU_DEVICE(int k) noexcept {
      constexpr auto cx = d3::cx, cy = d3::cy, cz = d3::cz;
      auto job = a[k];
      int i = job.source, j = job.target, q = job.q;
      auto p = ex.poseAt[ex.nodes[i].side];
      auto x = ex.grid.centre(ex.nodes[i].index),
           y = ex.grid.centre(ex.nodes[j].index);
      auto& slot = ex.outgoing[ex.slot(i, q, ex.reversed)];
      double sent = job.departure ? slot : 0.;
      double f = sent + post(native({}, x, p.before), {x.y, x.z}, p.before, q);
      double arriving = job.implicit * f;
      for (int r = job.first; r < job.end; ++r)
        arriving += view[r];
      auto m = native({}, y, p.after);
      YZ pos{y.y, y.z};
      double cu = cy[q] * m.uy + cz[q] * m.uz;
      double b =
          lbm3d::EquilibriumFromProjection(weight(q), cu, 1., 0., m.uy, m.uz) -
          lbm3d::GuoSourceFromProjection(cu, weight(q), cx[q], cy[q], cz[q], m,
                                         p.after.force(m, pos), 1.);
      if (job.arrival)
        slot = arriving / job.arrival - b;
      auto c = column(p.after, y, q);
      double lost = job.departure * sent - (arriving - job.arrival * b);
      for (int h = 0; h < 5; ++h)
        sums[k][h] += lost * c.a[h];
      double raw = job.departure * f - arriving;
      sums[k][5] += raw * cx[q];
      sums[k][6] += raw * cy[q];
      sums[k][7] += raw * cz[q];
      sums[k][8] += raw * (y.y * cz[q] - y.z * cy[q]);
    });
    auto load = engine->ReduceBodyLoad(geometry, motion.centre);
    for (int i = 0; i < 3; ++i)
      load.impulse[i] += motion.add.impulse[i];
    load.torque_impulse[0] += motion.add.torque_impulse[0];
    for (int i = 0; i < 3; ++i)
      body[i] += load.impulse[i];
    body[3] += load.torque_impulse[0];
    auto f = pose(spin, spin * (step + .5), true)
                 .rotate({load.impulse[1], load.impulse[2]});
    inertial[0] += f.y;
    inertial[1] += f.z;
  }

  Load totals(int step) const {
    if (replayFrame)
      std::cout << "PG_WALL_BUDGET " << step << " " << replaySum[0] << " "
                << replaySum[1] << " " << replaySum[2] << std::endl;
    Host<Load> h(integrated.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, integrated.begin(),
                     integrated.end(), h.begin());
    Load result{};
    for (auto const& row : h)
      for (int i = 0; i < 9; ++i)
        result[i] += row[i];
    std::cout << "PG_EB_WALL " << step;
    for (double x : result)
      std::cout << " " << x;
    for (double x : body)
      std::cout << " " << x;
    std::cout << std::endl;
    for (int j = 0; j < 3; ++j)
      AMREX_ALWAYS_ASSERT(std::abs(result[5 + j] - body[j]) / fluid < 1.e-11);
    Host<Arm> table(routeTorque.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, routeTorque.begin(),
                     routeTorque.end(), table.begin());
    long double mid = 0, offset = 0;
    for (auto a : table) {
      mid += a[0];
      offset += a[1];
    }
    auto residual = result[8] - (mid - offset);
    std::cout << "PG_EB_MOMENT " << step << " " << mid << " " << body[3] - mid
              << " " << offset << " " << residual << " " << inertial[0] << " "
              << inertial[1] << std::endl;
    AMREX_ALWAYS_ASSERT(std::abs(residual) / fluid < 1.e-11);
    return result;
  }
};

// In a uniformly turning periodic grid the two images of a boundary
// link have different inertial moment arms and frame velocities. Record
// the image change before in-place streaming. The 32-step experiment
// stops before the transverse seam can reach any of the wall sources.
void advanceFrame(Flow& flow, int step, double spin, Column& seam) {
  auto ex = flow.exchange(step * spin, spin, Scatter::S2, Phase::Integrated, 1);
  ex.reversed = step % 2;
  amrex::Gpu::DeviceScalar<Column> change(Column{});
  auto* out = change.dataPtr();
  amrex::ParallelFor(ex.count, [=] AMREX_GPU_DEVICE(int i) noexcept {
    auto n = ex.nodes[i];
    auto x = ex.grid.centre(n.index);
    if (std::abs(x.y) < .5 * ex.grid.ny - 1 &&
        std::abs(x.z) < .5 * ex.grid.nz - 1)
      return;
    auto p = ex.poseAt[n.side].after;
    Column delta{};
    for (int q = 1; q < 19; ++q) {
      auto a = shift(x, q);
      auto b = ex.grid.centre(ex.grid.move(n.index, q));
      if (a.y == b.y && a.z == b.z)
        continue;
      double amount = ex.outgoing[ex.slot(i, q, ex.reversed)];
      delta.add(amount, column(p, b, q));
      delta.add(-amount, column(p, a, q));
    }
    for (int j = 2; j < 5; ++j)
      amrex::Gpu::Atomic::Add(&out->a[j], delta.a[j]);
  });
  amrex::ParallelFor(
      ex.count, [=] AMREX_GPU_DEVICE(int i) noexcept { ex.full<true>(i); });
  seam.add(1., change.dataValue());
}

void run() {
  amrex::ParmParse pp("pg");
  int steps = 4, paired = 1, frameOnly = 0, incident = 0, shape = 1;
  double spin = 0, speed = .04;
  Relax law;
  std::string file;
  pp.get("package", file);
  pp.query("paired", paired);
  pp.query("frame_only", frameOnly);
  pp.query("steps", steps);
  AMREX_ALWAYS_ASSERT(frameOnly == 0 ||
                      (frameOnly == 1 && !paired && steps <= 32));
  bool ports = false;
  pp.query("ports", ports);
  AMREX_ALWAYS_ASSERT(!ports || !frameOnly);
  pp.query("spin", spin);
  pp.query("speed", speed);
  double wallSpin = 0.;
  if (pp.query("wall_spin", wallSpin)) {
    AMREX_ALWAYS_ASSERT(spin == 0 && !frameOnly && std::abs(wallSpin) == .001);
    std::cout << "PG_STUDY eb_linear_wall " << wallSpin << std::endl;
  }
  pp.query("tau", law.tau);
  pp.query("cs", law.cs);
  pp.query("incident", incident);
  pp.query("shape", shape);
  int open = -1;
  if (pp.query("open", open)) {
    AMREX_ALWAYS_ASSERT(
        (open == 0 || open == 1) && !frameOnly && ports && speed == .04 &&
        law.tau == .500144 && law.cs == .16 && steps % 2 == 0 &&
        (spin == 0 ? wallSpin == .001 : spin == .001 && wallSpin == 0) &&
        incident == paired && (!paired || shape == 2));
    std::cout << "PG_OPEN_INPUT "
              << (spin     ? "C"
                  : paired ? "B"
                           : "A")
              << " " << open << " " << steps << std::endl;
  }
  std::string control;
  if (pp.query("control", control)) {
    AMREX_ALWAYS_ASSERT(
        open == 1 &&
        (control == "packet" || control == "eb4" ||
         (paired && (control == "budget" || control == "eb4_144" ||
                     control == "empty" || control == "sectors144" ||
                     ((control == "coincident" || control == "direct" ||
                       control == "wake") &&
                      spin == 0)))));
    std::cout << "PG_STUDY open_control " << control << std::endl;
  }
  bool const coincident = control == "coincident";
  bool const direct = control == "direct";
  bool const packet = control == "packet" || direct;
  std::string fixed;
  if (pp.query("fixed_transport", fixed)) {
    AMREX_ALWAYS_ASSERT(
        open == 1 && paired && spin == 0 && incident &&
        (control.empty() || control == "packet" || control == "eb4") &&
        (fixed == "fragment" || fixed == "trace"));
    std::cout << "PG_STUDY fixed_transport " << fixed << std::endl;
  }
  int switchAt = 0;
  if (pp.query("switch_at", switchAt)) {
    AMREX_ALWAYS_ASSERT(open == 1 && paired && spin == 0 && incident &&
                        (control.empty() || control == "eb4") &&
                        (fixed.empty() || fixed == "fragment") &&
                        switchAt == 12568 && steps == 18850);
    std::cout << "PG_STUDY switch_at " << switchAt << std::endl;
  }
  bool const empty = control == "empty" || packet;
  int shear = 0;
  if (pp.query("shear", shear))
    AMREX_ALWAYS_ASSERT(packet && std::abs(shear) <= 1);
  int const sectors =
      control == "sectors144" || control == "eb4_144" ? 144 : 120;
  auto package = lbm3d::ReadCasePackage(file);
  if (!control.empty())
    std::cout << "PG_SUBDIVISIONS " << package.eb_subdivisions << std::endl;
  AMREX_ALWAYS_ASSERT(package.refined_levels.size() == 1);
  auto const size = lbm3d::LevelGeometry(package, 1).Domain().length();
  int const d = size[1] / 4;
  Grid grid{size[0], size[1], size[2]};
  double re = 0.;
  int window = 0;
  if (pp.query("stokes_re", re)) {
    // Quiescent single domain. Match viscous time, not lattice steps.
    AMREX_ALWAYS_ASSERT(
        !paired && !frameOnly && !ports && !incident && !spin && !speed &&
        !wallSpin && !law.cs && (law.tau == 1. || law.tau == .75) &&
        (std::abs(re) == .1 || std::abs(re) == .05) &&
        (d == 12 || d == 24 || d == 48) && size[1] == 4 * d &&
        size[2] == 4 * d && (size[0] == 2 * d || size[0] == 4 * d));
    bool extend = false;
    pp.query("extend", extend);
    if (extend)
      grid.nx = 4 * d;
    wallSpin = re * (law.tau - .5) / (3. * (.25 * d * d));
    window = d * d / 18 * (law.tau == 1. ? 1 : 2);
    AMREX_ALWAYS_ASSERT(steps == 4 * window);
    std::cout << "PG_STUDY stokes " << d << " " << package.eb_subdivisions
              << " " << grid.nx << " " << re << std::endl;
  } else {
    AMREX_ALWAYS_ASSERT(
        size == amrex::IntVect(48, 96, 96) &&
        package.eb_subdivisions ==
            ((control == "eb4" || control == "eb4_144") ? 4 : 2));
  }
  AMREX_ALWAYS_ASSERT((incident == 0 && shape == 1) ||
                      (incident == 1 && paired == 1 && law.tau < 1 &&
                       (shape == 1 || shape == 2)));
  auto const phase = incident ? Phase::Midpoint : Phase::Integrated;
  AMREX_ALWAYS_ASSERT(
      (paired == 0 || paired == 1) &&
      (spin == 0 || ((paired || frameOnly) && std::abs(spin) == .001)) &&
      (speed == 0 || speed == .04) && steps > 0 &&
      steps <= (open >= 0 ? 18850 : 6284) && law.tau > .5 && law.tau <= 1 &&
      law.cs >= 0 && law.cs <= .16 && (law.tau < 1 || law.cs == 0));
  std::cout << std::setprecision(17) << "PG_EB_INPUT " << paired << " " << spin
            << " " << speed << " " << law.tau << " " << law.cs << " " << steps
            << std::endl;
  if (incident)
    std::cout << "PG_STUDY surfel_incident_volume " << shape << " "
              << int(phase) << std::endl;
  bool const pgram3D = remap::usePgram3D(pp);
  AMREX_ALWAYS_ASSERT(!pgram3D || incident);
  Layout plan(grid, {shape, 18.}, sectors, paired, spin, phase,
              paired && shape == 1 ? 2 : 1,
              incident ? SlopeFit::Volume : SlopeFit::Anchored, pgram3D);

  AMREX_ALWAYS_ASSERT(plan.scaledClosure < 1.e-8 && plan.negative < 1.e-8);
  if (frameOnly) {
    AMREX_ALWAYS_ASSERT(plan.rows.empty() && plan.patches.empty());
    std::cout << "PG_STUDY eb_frame_only " << steps << std::endl;
    for (auto& node : plan.nodes) {
      std::swap(plan.lookup[node.index], plan.lookup[node.index + grid.size()]);
      node.side = 1;
    }
  }
  Body wall(file, package, plan, paired || frameOnly, frameOnly ? steps : 0,
            wallSpin, control);
  if (open >= 0)
    wall.fluid -= open_sphere::reserveRim(plan);
  Host<State> state;
  for (auto n : plan.nodes)
    state.push_back({0, 0, n.volume ? speed : 0., 0});
  if (packet)
    open_sphere::seedVortex(plan, state, paired);
  Flow flow(plan, state, law, true);
  std::unique_ptr<remap::Pgram3D> remapping;
  if (pgram3D) {
    AMREX_ALWAYS_ASSERT(
        open == 1 && incident && paired && fixed.empty() && !switchAt &&
        (control.empty() || control == "eb4" || control == "packet"));
    remapping = std::make_unique<remap::Pgram3D>(plan);
  }
  flow.enableAA(plan, incident != 0);
  if (incident)
    AMREX_ALWAYS_ASSERT(!flow.incident.empty() && flow.mix == 0 &&
                        flow.beta == 0 && flow.taps.empty() && !flow.capped);
  auto ex = flow.exchange(0, spin, Scatter::S2, phase, 1);
  amrex::ParallelFor(int(state.size()),
                     [=] AMREX_GPU_DEVICE(int i) noexcept { ex.beginAA(i); });
  if (packet)
    open_sphere::seedStress(ex, shear);
  Column initial{}, seam{};
  auto check = [&](int t) {
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, flow.old.begin(), flow.old.end(),
                     state.begin());
    auto load = empty ? Load{} : wall.totals(t);
    Column now{};
    double centroidShift = 0.;
    double peak = 0, volume = 0;
    auto p = pose(spin, spin * t, true);
    for (int i = 0; i < int(state.size()); ++i) {
      auto n = plan.nodes[i];
      auto u = state[i];
      if (!n.volume) {
        // The F inbox may borrow noncolliding macro slots, never AA links.
        if (remapping)
          AMREX_ALWAYS_ASSERT(n.band == Site::covered && u.r == 0 && u.x == 0 &&
                              u.y == 0 && u.z == 0);
        continue;
      }
      auto x = grid.centre(n.index);
      if (window && n.volume < 1)
        centroidShift += n.volume * ((n.position.y - x.y) * u.z -
                                     (n.position.z - x.z) * u.y);
      lbm3d::sliding::YZ r{x.y, x.z};
      if (n.side)
        r = p.rotate(r);
      now.add(n.volume, Column{{u.r, u.x, u.y, u.z, r.y * u.z - r.z * u.y}});
      volume += n.volume;
      peak = std::max(peak, u.norm());
    }
    AMREX_ALWAYS_ASSERT(std::abs(volume - wall.fluid) < 1.e-11 * volume);
    if (!t)
      initial = now;
    double maxerr = 0;
    now.add(-1, initial);
    if (window)
      std::cout << "PG_STOKES " << t << " " << now.a[4] << " " << centroidShift
                << " " << flow.wrap.dataValue() << std::endl;
    if (open < 0)
      now.a[4] -= flow.wrap.dataValue();
    now.add(-1., seam);
    std::cout << "PG_EB_BALANCE " << t;
    for (int j = 0; j < 5; ++j) {
      double e = (now.a[j] + load[j]) / volume;
      std::cout << " " << e;
      AMREX_ALWAYS_ASSERT(std::isfinite(e));
      maxerr = std::max(maxerr, std::abs(e));
    }
    std::cout << " " << flow.worst.dataValue() << " "
              << flow.readback.dataValue() << " " << peak << " "
              << flow.failure.dataValue() << std::endl;
    AMREX_ALWAYS_ASSERT(!flow.failure.dataValue() &&
                        flow.worst.dataValue() < 1.e-12 &&
                        flow.readback.dataValue() < 1.e-12 && maxerr < 1.e-11);
  };
  std::unique_ptr<PortBuffer> pressure;
  if (ports) {
    pressure = std::make_unique<PortBuffer>(amrex::GpuArray<double, 12>{});
    pressurePorts(flow, 0, *pressure);
  }
  check(0);
  if (open >= 0) {
    open_sphere::Bridge bridge(plan, flow, spin, phase);
    std::unique_ptr<open_sphere::Section> section;
    if (packet)
      section = std::make_unique<open_sphere::Section>(plan, ex);
    auto buffer =
        workspace<open_sphere::Incoming>(coincident ? plan.rows.size() : 0);
    bridge.advance = [&](int step) {
      if (!empty)
        wall.prepare(flow, step, spin, phase);
      // After the second turn change only the next transport. The native
      // AA slots, stresses, IBM histories and exterior levels stay intact.
      bool const switched = switchAt && step >= switchAt;
      if (remapping)
        remapping->advance(flow, step, spin);
      else if (switched ? fixed.empty() : !fixed.empty())
        open_sphere::alignedStep(flow, step, fixed == "trace");
      else if (coincident)
        open_sphere::coincidentStep(flow, step, buffer);
      else if (direct || control == "wake")
        open_sphere::directStep(flow, step);
      else
        flow.advance(step, spin, Scatter::S2, phase, 1, 0);
    };
    bridge.record = [&](int t) {
      if (section)
        section->record(ex, t);
      pressurePorts(flow, t, *pressure);
      if (t <= 4 || t == 32 || t == 33 || t % 128 == 0 || t == 6284 ||
          t == 12568 || t == steps) {
        seam = bridge.flux();
        check(t);
      }
    };
    auto driver = open_sphere::hierarchy(steps, open);
    open_sphere::Audit audit(bridge, open != 0);
    driver->Run(std::ref(audit), &bridge, std::ref(audit));
    if (remapping)
      remapping->report();
    AMREX_ALWAYS_ASSERT(bridge.step == steps);
    std::cout << "PG_OPEN_END " << steps << std::endl;
    return;
  }
  for (int t = 1; t <= steps; ++t) {
    wall.prepare(flow, t - 1, spin, phase);
    if (frameOnly)
      advanceFrame(flow, t - 1, spin, seam);
    else
      flow.advance(t - 1, spin, Scatter::S2, phase, 1, 0);
    if (pressure)
      pressurePorts(flow, t, *pressure);
    if (t <= 4 || t == 32 || t == 33 || t % 128 == 0 || t == steps ||
        (window && t % window == 0))
      check(t);
  }
  std::cout << "PG_EB_COMPLETE " << steps << std::endl;
}
} // namespace
int main(int argc, char** argv) {
  amrex::Initialize(argc, argv);
  AMREX_ALWAYS_ASSERT(amrex::ParallelDescriptor::NProcs() == 1);
  run();
  amrex::Finalize();
}
