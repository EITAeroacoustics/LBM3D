#ifndef LBM3D_TESTS_PGRAM_ALL_CHECK_H_
#define LBM3D_TESTS_PGRAM_ALL_CHECK_H_
#include "Pgram3D.H"

namespace lbm3d::sliding::pgram::all_check {
struct Address {
  int face, q, kind;
  Vec cell;
};

// Independent 3-D reference on native cells. Use the real panel and its
// translated edges, without the quarter mapping or axial decomposition.
inline void cut(Polyhedron& p, RevolutionMesh const& mesh, Address a) {
  auto const& panel = mesh.panels[a.face];
  Vec d = displacement(a.q), normal = panel.plane.normal;
  clip(p, panel.plane);
  clip(p, {normal * -1., dot(normal, d) - panel.plane.offset});
  auto const& v = panel.vertices;
  for (int i = 0; i < int(v.size()); ++i) {
    auto n = cross(v[(i + 1) % v.size()] - v[i], d);
    if (dot(n, panel.centre - v[i]) > 0)
      n = n * -1.;
    clip(p, {n, dot(n, v[i])});
  }
  mesh.inside(p, &d);
}
inline double reference(RevolutionMesh const& mesh, Address a, Address b,
                        double angle) {
  Vec half{.5, .5, .5};
  auto p = box(a.cell - half, a.cell + half);
  cut(p, mesh, a);
  double c = std::cos(angle), s = std::sin(angle);
  for (auto& face : p)
    for (auto& v : face)
      v = {v.x, c * v.y + s * v.z, c * v.z - s * v.y};
  for (int sign : {-1, 1}) {
    clip(p, coordinate(0, b.cell.x + sign * .5, sign));
    clip(p, coordinate(1, b.cell.y + sign * .5, sign));
    clip(p, coordinate(2, b.cell.z + sign * .5, sign));
  }
  cut(p, mesh, b);
  auto dir = DirectionMap::make(-angle);
  double share = (dir.left[a.q] == b.q ? 1 - dir.fraction : 0.) +
                 (dir.right[a.q] == b.q ? dir.fraction : 0.);
  return share * moments(p).volume;
}

// Exercise both projection consumers with order-one, non-affine data.
// Evaluate the dense affine projector explicitly on each original beam.
inline void checkModes(remap::Map map, Layout const& plan,
                       Host<remap::Basis> const& native) {
  auto& ex = map.ex;
  Host<Ticket> received(plan.fragments.size()),
      projected(plan.fragments.size());
  Host<State> scratch(all_volume::Inbox::size(received.size()));
  all_volume::Inbox inbox{scratch.data()};
  auto sample = [](int k, int s) {
    return s ? std::sin(.371 * k) : std::cos(.113 * k);
  };
  for (int k = 0; k < int(received.size()); ++k) {
    for (int s : {0, 1}) {
      projected[k].amount[s] = sample(k, s);
      received[k].amount[s] = sample(k, s) * plan.fragments[k].volume;
      inbox(k, s) = received[k].amount[s];
    }
    ex.raw[k] = {};
  }
  amrex::GpuArray<double, 2> audit{};
  map.audit = &audit;
  map.variation = projected.data();
  for (int i = 0; i < 2 * int(plan.beams.size()); ++i)
    map.projectSample(i);
  for (int i = 0; i < 2 * int(plan.patches.size()); ++i)
    remap::applyAll(map, inbox, i);
  AMREX_ALWAYS_ASSERT(!*ex.failure && audit[0] < 1.e-12 && audit[1] > 1.e-6);
  for (auto const& b : plan.beams)
    for (int i = b.first; i < b.end; ++i)
      for (int s : {0, 1}) {
        double value = sample(i, s);
        for (int j = b.first; j < b.end; ++j) {
          double coefficient = 1;
          for (int d = 0; d < 3; ++d)
            coefficient += native[i][d] * native[j][d];
          value -= coefficient * received[j].amount[s] / b.volume;
        }
        double result = ex.raw[i].amount[s] / plan.fragments[i].volume;
        AMREX_ALWAYS_ASSERT(std::abs(result - value) < 1.e-12 &&
                            std::abs(projected[i].amount[s] - value) < 1.e-12);
      }
}

// Compare the fused source with a second, independent read of every
// native fragment. Exercise both AA parities and nonzero post-collision stress.
inline void checkProjection(Layout const& plan,
                            all_volume::Plan const& geometry) {
  Host<State> data(plan.nodes.size());
  for (int i = 0; i < int(data.size()); ++i)
    data[i] = {1.e-5 * std::sin(.3 * i), 1.e-4 * std::cos(.11 * i),
               1.e-4 * std::sin(.13 * i), 1.e-4 * std::cos(.23 * i)};
  Flow flow(plan, data, Relax{.500144, .16}, true);
  flow.enableAA(plan, true);
  auto modes = remap::affineModes(plan);
  remap::SharedModes shared(plan, geometry);
  AMREX_ALWAYS_ASSERT(shared.rows.size() < modes.size() &&
                      shared.offsets.size() == plan.beams.size());
  Host<Ticket> reference(plan.fragments.size());
  constexpr double initial = -.731, spin = .001;
  for (int step = 0; step < 2; ++step) {
    auto ex = flow.exchange(initial + step * spin, spin, Scatter::S2,
                            Phase::Midpoint, 1);
    ex.tick = step + 1;
    ex.reversed = step != 0;
    if (!step)
      for (int i = 0; i < ex.count; ++i)
        ex.beginAA(i);
    flow.traces(ex);
    if (step) {
      double stress = 0;
      for (auto const& t : flow.faceK)
        stress = std::max(stress, magnitude(t.value));
      AMREX_ALWAYS_ASSERT(stress > 1.e-12);
    }
    remap::Map map{ex, modes.data(), reference.data(), nullptr};
    for (int i = 0; i < int(flow.jets.size()); ++i)
      map.decompose(i);
    flow.traces<true>(ex);
    map.modes = shared.rows.data();
    map.modeOffsets = shared.offsets.data();
    map.variation = ex.raw;
    for (int i = 0; i < 2 * int(flow.beams.size()); ++i)
      map.projectSample(i);
    double peak = 0;
    for (int i = 0; i < int(reference.size()); ++i)
      for (int s : {0, 1}) {
        double v = reference[i].amount[s];
        AMREX_ALWAYS_ASSERT(std::abs(v - ex.raw[i].amount[s]) < 1.e-12);
        peak = std::max(peak, std::abs(v));
      }
    AMREX_ALWAYS_ASSERT(peak > 1.e-12 && !flow.failure.dataValue());
    if (!step)
      flow.advance(step, spin, Scatter::S2, Phase::Midpoint, 1, initial);
    else
      checkModes(map, plan, modes);
  }
}

inline void run(bool localRings = false) {
  namespace av = all_volume;
  // R12 used to emit different sets of slivers with and without FMA.
  // A unit axial flight from band [1,2] cannot start in cell [-1,0].
  {
    RevolutionMesh cylinder({2, 12.}, 80, 1, localRings);
    for (int j = 0; j < 80; ++j) {
      int const face = cylinder.rings[13].first + j;
      for (auto v : cylinder.panels[face].vertices)
        AMREX_ALWAYS_ASSERT(v.x == 1 || v.x == 2);
      for (int q = 1; q < 19; ++q)
        if (displacement(q).x == 1)
          cylinder.intersections(face, q, [](amrex::IntVect iv, Moments) {
            AMREX_ALWAYS_ASSERT(iv[0] == 0 || iv[0] == 1);
          });
    }
  }
  int const r = 18, n = 120;
  Layout l({3 * r, 4 * r, 4 * r}, {2, double(r)}, n, true, .001,
           Phase::Midpoint, 1, SlopeFit::Volume, localRings);
  RevolutionMesh mesh(l.profile, n, 1, localRings);
  av::Plan plan(l);
  checkProjection(l, plan);
  av::View view{plan.shapes.view(),  plan.bins,
                plan.tiles.data(),   plan.starts.data(),
                plan.entries.data(), {plan.slots.data(), nullptr},
                plan.sectors.data(), nullptr};
  Host<Address> at(l.fragments.size());
  Host<Ticket> source(at.size());
  for (int f = 0; f < int(l.patches.size()); ++f) {
    auto p = l.patches[f];
    for (int j = p.first; j < p.end; ++j) {
      auto b = l.beams[j];
      auto d = displacement(b.q);
      int kind =
          p.area.x ? (d.y || d.z ? 4 : 3) : (d.x ? 2 : (d.y && d.z ? 1 : 0));
      for (int k = b.first; k < b.end; ++k) {
        auto x = l.grid.centre(l.nodes[l.fragments[k].inner].index);
        at[k] = {f, b.q, kind, x};
        source[k] = {{std::sin(.371 * k), std::cos(.113 * k)}};
      }
    }
  }
  if (localRings) {
    AMREX_ALWAYS_ASSERT(at.size() < 267056 && l.patches.size() < 54 * n);
    std::cout << "PG_RINGS";
    for (int k = 2 * r; k < 2 * r + mesh.bands(1); ++k) {
      auto band = mesh.rings[k];
      AMREX_ALWAYS_ASSERT(band.count % 4 == 0 &&
                          band.count == mesh.rings[k + mesh.bands(1)].count);
      std::cout << " " << band.count;
    }
    std::cout << std::endl;
  } else
    AMREX_ALWAYS_ASSERT(at.size() == 267056);
  av::Storage paired;
  paired.setup(plan);
  AMREX_ALWAYS_ASSERT(paired.offsets.size() == plan.slots.size() &&
                      paired.slotBytes() < plan.slots.size() * sizeof(int));
  av::Slots compact{paired.slots.data(), paired.offsets.data()};
  // Check every canonical bin, including cells touching the axes.
  // The reference indexes all turns and has no device piece expansion.
  auto host = [](auto const& device) {
    Host<int> v(device.size());
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, device.begin(), device.end(),
                     v.begin());
    return v;
  };
  auto starts = host(paired.starts), entries = host(paired.entries),
       parts = host(paired.part);
  for (int i = 0; i < int(plan.tiles.size()); ++i) {
    auto const& t = plan.tiles[i];
    for (int k = 0; k < 4 * t.copies; ++k)
      AMREX_ALWAYS_ASSERT(compact(paired.tiles[i], k) ==
                          plan.slots[t.base + k]);
    auto d = displacement(t.q);
    for (int j = 0; j < 4; ++j) {
      int turn = 0;
      auto cell = av::quarter(t.cell, j);
      int q = av::direction(int(d.x), av::quarter({d.y, d.z}, j));
      int id = plan.bins.canonical(t.family, q, int(std::floor(cell.y)),
                                   int(std::floor(cell.z)), turn);
      int next = t.first;
      for (int k = starts[id]; k < starts[id + 1]; ++k)
        if (entries[k] / 4 == i) {
          AMREX_ALWAYS_ASSERT(((entries[k] + turn) & 3) == j &&
                              parts[k] == next);
          ++next;
        }
      AMREX_ALWAYS_ASSERT(next == t.end);
    }
  }
  // Resolve all four slab weights independently. A missing shortcut
  // would otherwise pass the delivery check by running the old walk.
  int positive[2][2]{};
  auto checkSlabs = [&](av::Tile const& a, av::Tile const& b, av::Point r) {
    sweep::Common w;
    auto g = view.geometry;
    double area = g.common<true, true>(g.pieces[a.first], g.pieces[b.first], r,
                                       false, &w);
    double total = 0;
    for (int u = 0; u < 2; ++u)
      for (int v = 0; v < 2; ++v) {
        double ref = g.overlap<false>(u ? plan.tiles[a.mate] : a,
                                      v ? plan.tiles[b.mate] : b, r);
        AMREX_ALWAYS_ASSERT(std::abs(ref - w.v[u][v]) < 1.e-12);
        total += w.v[u][v];
        positive[u][v] += int(ref > 1.e-10);
      }
    AMREX_ALWAYS_ASSERT(std::abs(total - area) < 1.e-12);
  };
  for (auto const& a : plan.tiles)
    if (a.mate >= 0)
      checkSlabs(a, a, {1., 0.});
  auto input = upload(source);
  auto output = workspace<State>(av::Inbox::size(at.size()));
  auto gather = [&](double angle, Ticket const* values) {
    paired.gather(angle, values, {output.data()});
    Host<Ticket> result(at.size());
    for (int k = 0; k < int(at.size()); ++k) {
      auto v = output[k / 2];
      result[k] = k % 2 ? Ticket{{v.y, v.z}} : Ticket{{v.r, v.x}};
    }
    return result;
  };
  auto ones = upload(Host<Ticket>(at.size(), Ticket{{1., 1.}}));
  // Independently archived full Cartesian clipping sums (permute.cpp).
  struct Case {
    double angle, volume;
  };
  double pitch = 4 * Meridian::halfPi / n;
  for (auto test :
       {Case{0., 32760.0708128921}, Case{Meridian::halfPi, 32760.0708128921},
        Case{1.e-9, 32760.07078773}, Case{-.731, 24402.9164940965},
        Case{pitch / 2, 32168.2500508668}, Case{1.731, 29720.0186542892},
        Case{pitch, 31700.1918302397}, Case{-.001, 32735.0146161552},
        Case{.345, 27006.2269486014}}) {
    av::Pose pose(test.angle);
    Host<Ticket> capacity(at.size()), received(at.size());
    int checks[25]{}, transitions = 0;
    double groups[25]{}, error = 0;
    std::map<std::tuple<int, int, int>, double> pairs;
    for (int side : {0, 1})
      for (int i = 0; i < int(plan.tiles.size()); ++i) {
        auto const& a = plan.tiles[i];
        double rejected = 0;
        auto emit = [&](int j, int turn, double w) {
          AMREX_ALWAYS_ASSERT(w > 0 && std::isfinite(w));
          auto const& b = plan.tiles[j];
          AMREX_ALWAYS_ASSERT(a.copies == b.copies);
          // Bound missing positive mass even if signed input cancels it.
          auto rot = av::quarter(pose.rotation, side ? 4 - turn : turn);
          if (!(side ? view.possible(b, a, rot) : view.possible(a, b, rot)))
            rejected += w;
          if (side == 0 && a.mate >= 0 && b.mate >= 0 && test.angle == -.731)
            checkSlabs(a, b, rot);
          if (side == 0) {
            auto key = std::make_tuple(i, j, turn);
            AMREX_ALWAYS_ASSERT(pairs.emplace(key, w).second);
          } else {
            auto it = pairs.find({j, i, (4 - turn) % 4});
            AMREX_ALWAYS_ASSERT(it != pairs.end() && it->second == w);
            pairs.erase(it);
          }
          for (int k = 0; k < 4 * a.copies; ++k) {
            int u = plan.slots[a.base + k];
            int v = plan.slots[b.base + 4 * (k / 4) + (k + turn) % 4];
            if (u < 0 || v < 0)
              continue;
            capacity[u].amount[side] += w;
            received[u].amount[side] += w * source[v].amount[1 - side];
            if (side)
              continue;
            auto x = at[u], y = at[v];
            int group = 5 * x.kind + y.kind;
            groups[group] += w;
            if (pose.aligned >= 0) {
              auto ring = l.rings[l.patches[x.face].ring];
              int sector = (x.face - ring.first + ring.count -
                            pose.aligned * ring.count / 4) %
                           ring.count;
              AMREX_ALWAYS_ASSERT(y.face == ring.first + sector &&
                                  y.q == pose.forward.left[x.q]);
            }
            bool change = localRings && group == 24 && transitions < 64 &&
                          l.rings[l.patches[x.face].ring].count !=
                              l.rings[l.patches[y.face].ring].count;
            if (test.angle == -.731 && w > 1.e-10 &&
                (checks[group] < 64 || change)) {
              transitions += int(change);
              double ref = reference(mesh, x, y, test.angle);
              error = std::max(error, std::abs(w - ref));
              ++checks[group];
            }
          }
        };
        view.visit<1, false>(i, side, pose, emit);
        AMREX_ALWAYS_ASSERT(rejected < 1.e-12);
      }
    AMREX_ALWAYS_ASSERT(pairs.empty());
    // Compare the screened, single-pass delivery to both original walks.
    auto actual = gather(test.angle, input.data());
    // A uniform positive source exposes a missing or double-counted
    // mirror even when the two signed inputs would cancel.
    auto actualCapacity = gather(test.angle, ones.data());
    double excess = 0, total = 0;
    long double work[2]{};
    for (int i = 0; i < int(at.size()); ++i) {
      total += actualCapacity[i].amount[0];
      for (int side : {0, 1}) {
        double measured = actualCapacity[i].amount[side];
        AMREX_ALWAYS_ASSERT(std::abs(measured - capacity[i].amount[side]) <
                            1.e-12);
        double diff = measured - l.fragments[i].volume;
        excess = std::max(excess, pose.aligned >= 0 ? std::abs(diff) : diff);
        AMREX_ALWAYS_ASSERT(std::abs(actual[i].amount[side] -
                                     received[i].amount[side]) < 1.e-12);
        work[side] += source[i].amount[side] * actual[i].amount[side];
      }
    }
    double adjoint = std::abs(work[0] - work[1]) / total;
    for (int k : {0, 6, 12, 18, 24})
      AMREX_ALWAYS_ASSERT(groups[k] > 0);
    if (test.angle == -.731)
      for (int k : {0, 6, 12, 18, 24, 14, 22})
        AMREX_ALWAYS_ASSERT(checks[k] > 0);
    if (localRings && test.angle == -.731)
      AMREX_ALWAYS_ASSERT(transitions > 0);
    std::cout << "PG_ALL " << test.angle << " volume " << total << " capacity "
              << excess << " adjoint " << adjoint << " error " << error
              << " side_cap " << groups[14] << " cap_side " << groups[22]
              << std::endl;
    AMREX_ALWAYS_ASSERT(excess < 1.e-12 && error < 1.e-12 && adjoint < 1.e-12 &&
                        std::abs(total - test.volume) < 1.e-7);
  }
  for (auto& row : positive)
    for (auto count : row)
      AMREX_ALWAYS_ASSERT(count > 0);
  std::cout << "PG_ALL_COMPLETE " << at.size() << " " << plan.tiles.size()
            << " " << plan.shapes.pieces.size() << std::endl;
}
} // namespace lbm3d::sliding::pgram::all_check
#endif
