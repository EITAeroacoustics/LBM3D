#ifndef LBM3D_TESTS_PGRAM_3D_H_
#define LBM3D_TESTS_PGRAM_3D_H_
#include "PgramAll.H"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <limits>
#include <map>
#include <AMReX_ParmParse.H>

namespace lbm3d::sliding::pgram::remap {

// Require both identifiers. Never quietly reinterpret a historical S, SR
// or equal-ring U command as the adaptive all-direction Pgram-3D remap.
inline bool usePgram3D(amrex::ParmParse const& pp) {
  int method = 0;
  bool localRings = false;
  bool const requested = pp.query("remap_volume", method);
  pp.query("ring_sampling", localRings);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      (!requested && !localRings) || (method == 3 && localRings),
      "Only Pgram-3D is supported: pg.remap_volume=3 pg.ring_sampling=1");
  return requested;
}

// Apply the existing incident interpolation to a unit basis vector.
// Opposite directions share storage, but only the incident one is active.
AMREX_GPU_HOST_DEVICE inline double share(DirectionMap const& map,
                                          Incident const& mask, int r, int q) {
  if (!mask.has(q) || (q != map.left[r] && q != map.right[r]))
    return 0;
  Incident unit{};
  unit.mask = mask.mask;
  unit.set(q, 1.);
  return map.read(unit, r);
}

// Quarter turns, axial translations and opposite caps already share tiles.
// Keep native fragment order. A rotated beam can have a different ordering
// or a different numerical rank on a thin cut, even for the same footprint.
struct SharedModes {
  Host<Basis> rows;
  Host<int> offsets;

  SharedModes(Layout const& plan, all_volume::Plan const& geometry) {
    Host<int> tile(plan.fragments.size(), -1);
    for (int i = 0; i < int(geometry.tiles.size()); ++i) {
      auto const& t = geometry.tiles[i];
      for (int j = 0; j < 4 * t.copies; ++j) {
        int k = geometry.slots[t.base + j];
        if (k >= 0)
          tile[k] = i;
      }
    }
    AMREX_ALWAYS_ASSERT(std::find(tile.begin(), tile.end(), -1) == tile.end());
    auto native = affineModes(plan);
    std::map<Host<int>, Host<int>> families;
    offsets.reserve(plan.beams.size());
    for (auto const& b : plan.beams) {
      auto& group =
          families[Host<int>(tile.begin() + b.first, tile.begin() + b.end)];
      auto it = std::find_if(group.begin(), group.end(), [&](int offset) {
        return equivalent(plan, b, native.data() + b.first,
                          rows.data() + offset);
      });
      if (it == group.end()) {
        group.push_back(int(rows.size()));
        rows.insert(rows.end(), native.begin() + b.first,
                    native.begin() + b.end);
        offsets.push_back(group.back());
      } else
        offsets.push_back(*it);
    }
  }

  // A rotation may mix the three orthonormal columns. Compare the induced
  // projector B B^T W, with the actual native volume weights W. Its
  // transpose acts on received amounts. Never chain approximate matches.
  static bool equivalent(Layout const& plan, Beam b, Basis const* a,
                         Basis const* c) {
    constexpr double roundoff = 128 * std::numeric_limits<double>::epsilon();
    for (int i = 0; i < b.end - b.first; ++i) {
      double error = 0;
      for (int j = 0; j < b.end - b.first; ++j) {
        double x = 0, y = 0;
        for (int d = 0; d < 3; ++d) {
          x += a[i][d] * a[j][d];
          y += c[i][d] * c[j][d];
        }
        error += std::abs(x - y) * plan.fragments[b.first + j].volume;
      }
      if (!(error <= roundoff * b.volume))
        return false;
    }
    return true;
  }
};

struct Map {
  Exchange ex;
  Basis const* modes;
  Ticket* variation;
  amrex::GpuArray<double, 2>* audit;
  int const* modeOffsets = nullptr;

  // Reconstruct the source's own affine packet, including kinetic stress.
  // Only deviations within this beam are new. Its mean is already carried
  // by Exchange::collide via Incident and must not be added a second time.
  AMREX_GPU_DEVICE void decompose(int id) const {
    constexpr auto opp = d3q19::opposite;
    int s = id % 2;
    auto const panel = ex.patches[id / 2];
    auto const frame = ex.poseAt[s];
    auto const p = frame.before;
    auto const jet = ex.jets[id];
    auto const stress = ex.faceK[id].rotate({p.c, -p.s});
    for (int j = panel.first; j < panel.end; ++j) {
      auto b = ex.beams[j];
      int q = s ? b.q : opp[b.q];
      Vec centre = s ? b.centre : shift(b.centre, b.q);
      auto u = jet.value +
               jet.derivative.shift(frame.world(delta(centre, panel.centre)));
      double integral = 0;
      for (int k = b.first; k < b.end; ++k) {
        auto e = ex.fragments[k];
        auto const x = ex.grid.centre(ex.nodes[s ? e.inner : e.outer].index);
        auto const d = delta(s ? e.point : shift(e.point, b.q), panel.centre);
        Column ignored{};
        double const actual = ex.gather(ignored, e, s, q, b.q) / e.volume;
        auto change =
            jet.derivative.shift(frame.world(delta(e.point, b.centre)));
        double const reference =
            population(u, x, p, q) +
            kinetic(stress.at(d.x, d.y, d.z), native(u, x, p), q) +
            tangent(u, change, centre, p, q);
        variation[k].amount[s] = actual - reference;
        integral += e.volume * (actual - reference);
      }
      projectSource(b, s, modes + b.first, integral);
    }
  }

  AMREX_GPU_DEVICE void projectSource(Beam b, int s, Basis const* basis,
                                      double integral) const {
    double const mean = integral / b.volume;
    Basis moment{};
    for (int k = b.first; k < b.end; ++k) {
      double const portion =
          ex.fragments[k].volume / b.volume * (variation[k].amount[s] - mean);
      for (int i = 0; i < 3; ++i)
        moment[i] += portion * basis[k - b.first][i];
    }
    for (int k = b.first; k < b.end; ++k) {
      auto& v = variation[k].amount[s];
      v -= mean;
      for (int i = 0; i < 3; ++i)
        v -= moment[i] * basis[k - b.first][i];
    }
  }

  // The full remap uses native indices. Each beam owns a disjoint interval.
  AMREX_GPU_DEVICE void projectSample(int id) const {
    auto b = ex.beams[id / 2];
    int s = id % 2;
    double integral = 0;
    for (int k = b.first; k < b.end; ++k)
      integral += ex.fragments[k].volume * variation[k].amount[s];
    projectSource(b, s, modes + modeOffsets[id / 2], integral);
  }
};

AMREX_GPU_DEVICE inline void projectReceived(Map const& map, int beam, int s,
                                             all_volume::Inbox const& received,
                                             Column& flux, double& peak,
                                             double& closure) {
  auto const b = map.ex.beams[beam];
  int const base = map.modeOffsets[beam];
  // The reverse transport uses exactly the transpose. Apply the
  // adjoint of the source's volume projection on the receiving beam.
  constexpr auto opp = d3q19::opposite;
  auto const& ex = map.ex;
  double mean = 0, mass = 0;
  Basis moment{};
  for (int k = 0; k < b.end - b.first; ++k) {
    double amount = received(b.first + k, s) / b.volume;
    mean += amount;
    for (int i = 0; i < 3; ++i)
      moment[i] += amount * map.modes[base + k][i];
  }
  for (int k = 0; k < b.end - b.first; ++k) {
    auto e = ex.fragments[b.first + k];
    double affine = mean;
    for (int i = 0; i < 3; ++i)
      affine += moment[i] * map.modes[base + k][i];
    auto& raw = ex.raw[b.first + k].amount[s];
    double old = raw;
    raw += received(b.first + k, s) - e.volume * affine;
    auto pos = ex.grid.centre(ex.nodes[s ? e.inner : e.outer].index);
    flux.add(old - raw, column(ex.poseAt[s].after, pos, s ? opp[b.q] : b.q));
    mass += raw - old;
    peak = amrex::max(peak, std::abs(raw - old) / b.volume);
  }
  double err = std::abs(mass) / b.volume;
  if (!(err < 1.e-12))
    amrex::Gpu::Atomic::CAS(ex.failure, 0, 17);
  closure = amrex::max(closure, err);
}

AMREX_GPU_DEVICE inline void applyAll(Map const& map,
                                      all_volume::Inbox received, int id) {
  auto const& ex = map.ex;
  auto p = ex.patches[id / 2];
  auto flux = ex.systems[id].flux;
  double peak = 0, closure = 0;
  for (int i = p.first; i < p.end; ++i)
    projectReceived(map, i, id % 2, received, flux, peak, closure);
  ex.systems[id].flux = flux;
  amrex::Gpu::Atomic::Max(&(*map.audit)[0], closure);
  amrex::Gpu::Atomic::Max(&(*map.audit)[1], peak);
}

class Pgram3D {
  all_volume::Storage full;
  Device<int> modeOffsets;
  Device<Basis> modes;
  Device<State> dedicated;
  amrex::Gpu::DeviceScalar<amrex::GpuArray<double, 2>> audit{
      amrex::GpuArray<double, 2>{}};

public:
  explicit Pgram3D(Layout const& plan) {
    using Clock = std::chrono::steady_clock;
    if (!plan.phaseCounts.empty()) {
      std::cout << "PG_RINGS";
      int side = 2 * int(plan.profile.radius);
      int end = side + (int(plan.rings.size()) - side) / 2;
      for (int i = side; i < end; ++i)
        std::cout << " " << plan.rings[i].count;
      std::cout << std::endl;
    }
    auto start = Clock::now();
    {
      all_volume::Plan geometry(plan);
      full.setup(geometry);
      SharedModes shared(plan, geometry);
      modes = upload(shared.rows);
      modeOffsets = upload(shared.offsets);
    }
    auto states = all_volume::Inbox::size(plan.fragments.size());
    if (states > plan.nodes.size())
      dedicated = workspace<State>(states);
    auto const indexBytes = modeOffsets.capacity() * sizeof(int);
    auto const modeBytes = modes.capacity() * sizeof(Basis);
    auto const ticketBytes = dedicated.capacity() * sizeof(State);
    double seconds =
        std::chrono::duration<double>(Clock::now() - start).count();
    std::cout << "PG_STUDY all_volume " << plan.fragments.size() << " "
              << (full.bytes() + indexBytes + modeBytes + ticketBytes) << " "
              << full.tiles.size() << " " << full.pieces.size() << " "
              << full.bytes() << " " << seconds << " shared_basis "
              << modeOffsets.size() << " " << modes.size() << " " << indexBytes
              << " " << modeBytes << " " << ticketBytes << " state_inbox "
              << states << " " << plan.nodes.size() << " " << full.slots.size()
              << " " << full.offsets.size() << " " << full.slotBytes();
    std::cout << std::endl;
  }
  void report() {
    auto x = audit.dataValue();
    AMREX_ALWAYS_ASSERT(x[0] < 1.e-12 && std::isfinite(x[1]));
    std::cout << "PG_REMAP " << x[0] << " " << x[1] << std::endl;
  }
  // Single-process AA research harness. Preserve the native chord, edge,
  // split traction and pair solve before streaming either side.
  void advance(Flow& flow, int step, double spin, double initial = 0) {
    AMREX_ALWAYS_ASSERT(flow.owner < 0 && !flow.peer &&
                        !flow.incident.empty() && !flow.aa.empty() &&
                        flow.mix == 0 && flow.beta == 0 && flow.taps.empty() &&
                        !flow.capped && !full.tiles.empty() &&
                        flow.fragments.size() == std::size_t(full.fragments) &&
                        modeOffsets.size() == flow.beams.size());
    auto ex = flow.exchange(initial + spin * step, spin, Scatter::S2,
                            Phase::Midpoint, 1);
    ex.tick = step + 1;
    ex.reversed = step % 2;
    flow.traces<true>(ex);
    int const sides = int(flow.jets.size());
    // Sample writes deviations into raw. Project and gather on the same
    // stream before collide restores the native packet.
    bool const reuse = dedicated.empty();
    all_volume::Inbox received{reuse ? ex.next : dedicated.data()};
    Map map{ex, modes.data(), ex.raw, audit.dataPtr(), modeOffsets.data()};
    amrex::ParallelFor(
        2 * int(flow.beams.size()),
        [=] AMREX_GPU_DEVICE(int i) noexcept { map.projectSample(i); });
    flow.passAndRidge(ex);
    // After the last macro reader, incident S2 uses saved traces and AA
    // populations. The in-place macro field is dead until full/stream
    // rebuild it. Keep the source and both receive lanes disjoint.
    AMREX_ALWAYS_ASSERT(
        ex.incident && ex.trace && ex.outgoing && ex.bandState &&
        ex.old == ex.next &&
        (!reuse ||
         flow.old.size() >= all_volume::Inbox::size(flow.fragments.size())));
    full.gather(initial + spin * (step + .5), ex.raw, received);
    amrex::ParallelFor(sides,
                       [=] AMREX_GPU_DEVICE(int i) noexcept { ex.collide(i); });
    amrex::ParallelFor(sides, [=] AMREX_GPU_DEVICE(int i) noexcept {
      applyAll(map, received, i);
    });
    flow.balanceAndRealize(ex);
    auto wrap = flow.wrap.dataPtr();
    amrex::ParallelFor(
        2 * ex.grid.nx * (ex.grid.ny + ex.grid.nz),
        [=] AMREX_GPU_DEVICE(int i) noexcept { ex.periodic(i, wrap); });
    int const borrowed =
        reuse ? int(all_volume::Inbox::size(flow.fragments.size())) : 0;
    amrex::ParallelFor(ex.count, [=] AMREX_GPU_DEVICE(int i) noexcept {
      // Wall and open-rim placeholders carry no macro and neither stream
      // kernel writes them. Leave their independent AA link storage alone.
      if (i < borrowed && ex.nodes[i].band == Site::covered)
        ex.next[i] = {};
      else
        ex.full<true>(i);
    });
    amrex::ParallelFor(int(flow.rows.size()),
                       [=] AMREX_GPU_DEVICE(int i) noexcept {
                         ex.stream<true>(ex.rows[i].site);
                       });
  }
};
} // namespace lbm3d::sliding::pgram::remap
#endif
