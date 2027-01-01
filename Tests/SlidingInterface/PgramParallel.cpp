// A minimal two-domain check. No volume data or AA slots cross MPI.
// Only this research fixture emits diagnostic snapshots for comparison.
#include "PgramPeer.H"
#include "PgramCheckpoint.H"
#include <AMReX.H>
#include <AMReX_ParmParse.H>
#include <array>
#include <chrono>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>

namespace {
using namespace lbm3d::sliding::pgram;
namespace pd = amrex::ParallelDescriptor;
constexpr Grid grid{36, 48, 48};
constexpr int sectors = 80;

template <class T> Host<T> download(Device<T> const& v) {
  Host<T> data(v.size());
  if (!data.empty())
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, v.begin(), v.end(),
                     data.begin());
  return data;
}

void save(int t, Layout const& l, Flow const& flow, Host<State> const& states) {
  auto aa = download(flow.aa);
  auto nodes = download(flow.nodes);
  auto stress = download(flow.tensors);
  for (int s = 0; s < 2; ++s) {
    if (l.owner >= 0 && l.owner != s)
      continue;
    auto filename =
        "native-" + std::to_string(s) + "-" + std::to_string(t) + ".bin";
    std::ofstream out(filename, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    // Physical grid order, independent of local Site and AA orientation.
    for (int j = 0; j < grid.size(); ++j) {
      int i = l.find(j, s);
      if (i < 0)
        continue;
      auto a = states[i];
      int b = stress.empty() ? -1 : nodes[i].stress;
      lbm3d::sliding::Stress k{};
      if (b >= 0)
        k = stress[b];
      double v[32] = {double(j),
                      l.nodes[i].volume,
                      double(b >= 0),
                      a.r,
                      a.x,
                      a.y,
                      a.z,
                      k.xx,
                      k.xy,
                      k.xz,
                      k.yy,
                      k.yz,
                      k.zz};
      for (int q = 0; q < 19; ++q) {
        int const n = l.find(grid.move(j, q), s);
        auto slot = t % 2 && n >= 0
                        ? lbm3d::d3q19::opposite[q] * states.size() + n
                        : q * states.size() + i;
        v[13 + q] = aa[slot];
      }
      out.write(reinterpret_cast<char const*>(v), sizeof v);
    }
    out.close();
  }
}
void run() {
  int const ranks = pd::NProcs(), rank = pd::MyProc();
  AMREX_ALWAYS_ASSERT(ranks == 1 || ranks == 2);
  amrex::ParmParse pp("pg");
  int steps = 4, fail = -1, incident = 0, shape = 1;
  Relax law{.500144, .16};
  double spin = .001, initial = 2 * std::acos(-1.) / sectors - .0015;
  pp.query("steps", steps);
  pp.query("fail", fail);
  pp.query("tau", law.tau);
  pp.query("cs", law.cs);
  pp.query("spin", spin);
  pp.query("initial", initial);
  pp.query("incident", incident);
  pp.query("shape", shape);
  AMREX_ALWAYS_ASSERT(shape == 1 || shape == 2);
  AMREX_ALWAYS_ASSERT(!pp.contains("phase") &&
                      (incident == 0 || (incident == 1 && law.tau < 1)));
  auto const phase = incident ? Phase::Midpoint : Phase::Integrated;
  AMREX_ALWAYS_ASSERT(steps >= 1 && steps <= 65 && spin >= -.001 &&
                      spin <= .001 && std::isfinite(initial) && fail >= -1 &&
                      fail < ranks && law.tau > .5 && law.tau <= 1 &&
                      law.cs >= 0 && law.cs <= .16 &&
                      (law.tau < 1 || law.cs == 0));
  // A different stress model changes the peer message size. Check before
  // constructing the peer or entering any optional checkpoint collectives.
  std::array<double, 7> const config{
      law.tau,       law.cs,           spin,         initial,
      double(steps), double(incident), double(shape)};
  auto root = config;
  pd::Bcast(root.data(), int(root.size()), pd::IOProcessorNumber());
  AMREX_ALWAYS_ASSERT(root == config);
  std::cout << std::setprecision(17) << "PG_CONFIG " << rank << " " << law.tau
            << " " << law.cs << " " << spin << " " << initial << " " << steps
            << std::endl;
  Layout l(grid, {shape, 12.}, sectors, true, spin, phase, shape == 1 ? 2 : 1,
           incident ? SlopeFit::Volume : SlopeFit::Anchored);
  AMREX_ALWAYS_ASSERT(l.scaledClosure < 1.e-8 && l.negative < 1.e-8 &&
                      !l.chords.empty());
  std::cout << "PG_GEOMETRY " << rank << " " << l.profile.shape << std::endl;
  std::string checkpoint, restart;
  pp.query("checkpoint", checkpoint);
  pp.query("restart", restart);
  std::unique_ptr<DomainCheckpoint> archive;
  if (!checkpoint.empty() || !restart.empty()) {
    AMREX_ALWAYS_ASSERT(fail < 0);
    archive =
        std::make_unique<DomainCheckpoint>(l, law, spin, initial, incident);
  }
  std::unique_ptr<DomainPeer> peer;
  if (ranks == 2) {
    l.retain(rank);
    peer = std::make_unique<DomainPeer>(rank, l.patches.size(), law.active(),
                                        incident);
  }
  Host<State> start;
  Frame p{lbm3d::sliding::pose(spin, initial, true), {}};
  for (auto n : l.nodes) {
    auto x = n.side ? p.world(n.position) : n.position;
    start.push_back({.0001 * std::cos(.13 * x.x),
                     .012 + .002 * std::sin(.12 * x.y), .015,
                     -.008 + .003 * std::cos(.11 * x.x + .08 * x.y)});
  }
  Flow flow(l, start, law, true, peer.get());
  flow.enableAA(l, incident);
  if (incident) {
    AMREX_ALWAYS_ASSERT(flow.incident.size() == 2 * l.patches.size() &&
                        flow.mix == 0 && flow.beta == 0 && flow.taps.empty());
    std::cout << "PG_INCIDENT " << rank << " " << int(phase) << " "
              << flow.incident.size() << std::endl;
  }
  auto ex = flow.exchange(initial, spin, Scatter::S2, phase, 1);
  amrex::ParallelFor(int(start.size()),
                     [=] AMREX_GPU_DEVICE(int i) noexcept { ex.beginAA(i); });
  std::cout << std::setprecision(17) << "PG_NATIVE " << rank << " "
            << l.nodes.size() << " " << l.rows.size() << " " << flow.aa.size()
            << " " << flow.tensors.size() << " " << l.chords.size()
            << std::endl;
  double initialTotal[5]{};
  auto audit = [&](int t) {
    auto v = download(flow.old);
    auto frame = lbm3d::sliding::pose(spin, initial + spin * t, true);
    double a[6]{};
    int failure = flow.failure.dataValue();
    for (std::size_t i = 0; i < v.size(); ++i) {
      auto n = l.nodes[i];
      auto x = grid.centre(n.index);
      lbm3d::sliding::YZ pos{x.y, x.z};
      if (n.side)
        pos = frame.rotate(pos);
      a[0] += n.volume * v[i].r;
      a[1] += n.volume * v[i].x;
      a[2] += n.volume * v[i].y;
      a[3] += n.volume * v[i].z;
      a[4] += n.volume * (pos.y * v[i].z - pos.z * v[i].y);
      a[5] += n.volume;
    }
    a[4] -= flow.wrap.dataValue();
    double error[2]{flow.worst.dataValue(), flow.readback.dataValue()};
    pd::ReduceRealSum(a, 6);
    pd::ReduceRealMax(error, 2);
    pd::ReduceIntMax(failure);
    if (failure) {
      amrex::Print() << "PG_PAIR_FAILURE " << t << " " << failure << std::endl;
      amrex::Abort("Pgram domain failure");
    }
    AMREX_ALWAYS_ASSERT(std::abs(a[5] - grid.size()) < 1.e-11 * grid.size());
    double defect = 0;
    for (int k = 0; k < 5; ++k) {
      if (!t)
        initialTotal[k] = a[k];
      double d = std::abs(a[k] - initialTotal[k]) / a[5];
      AMREX_ALWAYS_ASSERT(std::isfinite(d));
      defect = std::max(d, defect);
    }
    amrex::Print() << std::setprecision(17) << "PG_PAIR_AUDIT " << t << " "
                   << error[0] << " " << error[1] << " " << defect << std::endl;
    AMREX_ALWAYS_ASSERT(error[0] < 1.e-12 && error[1] < 1.e-12 &&
                        defect < 1.e-11);
    if (t)
      save(t, l, flow, v);
  };
  audit(0);
  if (fail == rank) {
    auto* f = flow.failure.dataPtr();
    amrex::ParallelFor(1, [=] AMREX_GPU_DEVICE(int) noexcept { *f = 91; });
  }
  int completed = 0;
  if (!restart.empty()) {
    completed = archive->transfer(restart, l, flow, steps, true);
    audit(completed);
  }
  for (int i = completed + 1; i <= steps; ++i) {
    flow.advance(i - 1, spin, Scatter::S2, phase, 1, initial);
    if (i == 1 || i == 2 || i == 4 || i == steps)
      audit(i);
  }
  if (!checkpoint.empty())
    archive->transfer(checkpoint, l, flow, steps, false);
  if (peer) {
    auto cap = peer->capacity();
    std::cout << "PG_WIRE " << rank << " " << peer->bytes() << " " << cap.pinned
              << " " << cap.device << std::endl;
  }
  pd::Barrier();
  amrex::Print() << "PG_PAIR_COMPLETE " << ranks << " " << steps << std::endl;
}
} // namespace

int main(int argc, char** argv) {
  amrex::Initialize(argc, argv);
  try {
    run();
  } catch (std::exception const& e) {
    amrex::Abort(e.what());
  }
  amrex::Finalize();
}
