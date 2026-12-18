#include "ChannelCheckpoint.H"
#include "ChannelFlux.H"
#include "ChannelProfile.H"
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <PhysicalPopulations.H>
#include <PhysicalStateDiagnostics.H>
#include <Spalding.H>

#include <AMReX.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <cmath>
#include <iomanip>
#include <optional>

namespace {
using namespace amrex;
constexpr Real friction = 0.004;
constexpr Real nu = friction / 587.19;
constexpr Real drive = friction * friction;

// Optional pilot audit. Two FP64 sums per sampled x,z point, owned by
// its old-state FAB. Integrate every request in [begin,end) on device.
// Reuse the profile reduction at end, including when a rank has no slice.
class WallIntegral {
  MultiFab m_sum;
  Gpu::DeviceVector<int> m_boxes;
  Real m_distance;
  int m_begin = 0;

public:
  WallIntegral(lbm3d::LBM3D const& solver, int layer)
      : m_distance((layer - .5) * solver.TimeStep()), m_begin(solver.Step()) {
    auto const& field = solver.DistributionState();
    auto const& domain = solver.DomainGeometry().Domain();
    BoxList samples;
    Vector<int> owners, sources;
    for (int j : {layer - 1, domain.length(1) - layer}) {
      Box plane = domain;
      plane.setRange(1, j);
      for (auto const& [index, part] : field.boxArray().intersections(plane)) {
        samples.push_back(part);
        owners.push_back(field.DistributionMap()[index]);
        sources.push_back(index);
      }
    }
    m_sum.define(BoxArray(std::move(samples)), DistributionMapping(owners), 2,
                 0);
    Vector<int> local;
    for (int index : m_sum.IndexArray()) {
      int const source = field.localindex(sources[index]);
      AMREX_ALWAYS_ASSERT(source >= 0);
      local.push_back(source);
    }
    m_boxes.resize(local.size());
    if (!local.empty())
      Gpu::copy(Gpu::hostToDevice, local.begin(), local.end(), m_boxes.begin());
  }

  void Accumulate(lbm3d::LBM3D const& solver) {
    auto const input = solver.DistributionState().const_arrays();
    auto const reader = solver.MakePhysicalPopulationReader();
    auto const output = m_sum.arrays();
    auto const* boxes = m_boxes.data();
    Real const distance = m_distance;
    bool const reset = solver.Step() == m_begin;
    ParallelFor(m_sum, [=] AMREX_GPU_DEVICE(int face, int i, int j,
                                            int k) noexcept {
      int const local = boxes[face];
      auto const m = reader.ReadMoments(input[local], local, i, j, k);
      Real const speed = std::sqrt(m.ux * m.ux + m.uz * m.uz);
      auto const wall = lbm3d::SpaldingLaw::Solve(speed, distance, nu, m.rho);
      AMREX_ALWAYS_ASSERT(wall.converged);
      Real const scale = speed > 0 ? wall.stress_magnitude / speed : 0.;
      auto const& sum = output[face];
      for (int d = 0; d < 2; ++d)
        sum(i, j, k, d) =
            (reset ? 0. : sum(i, j, k, d)) + scale * (d == 0 ? m.ux : m.uz);
    });
    Gpu::streamSynchronize();
  }
  int Begin() const { return m_begin; }
  void Collect(Real* sums, int ny, int end) {
    AMREX_ALWAYS_ASSERT(end > m_begin);
    auto const input = m_sum.const_arrays();
    ParallelFor(
        m_sum, [=] AMREX_GPU_DEVICE(int face, int i, int j, int k) noexcept {
          int const offset = j < ny / 2 ? 0 : 2;
          for (int d = 0; d < 2; ++d)
            Gpu::Atomic::Add(sums + offset + d, input[face](i, j, k, d));
        });
    m_begin = end;
  }
};

template <typename Relaxation>
void CollectStresses(lbm3d::LBM3D const& solver,
                     lbm3d::PhysicalPopulationReader reader,
                     Relaxation relaxation, Real tau, GpuArray<Real, 3> impulse,
                     Real* data) {
  auto const& field = solver.DistributionState();
  auto const input = field.const_arrays();
  ParallelFor(field,
              [=] AMREX_GPU_DEVICE(int local, int i, int j, int k) noexcept {
                constexpr auto cx = lbm3d::d3q19::cx;
                constexpr auto cy = lbm3d::d3q19::cy;
                constexpr auto cz = lbm3d::d3q19::cz;
                Real incoming[lbm3d::d3q19::ndir];
                reader.ReadCell(input[local], i, j, k, incoming);
                auto const m = reader.MomentsFrom(incoming, local, i, j, k);
                Real const effective = relaxation.template EffectiveTau<true>(
                    incoming, m, cx.data(), cy.data(), cz.data(), impulse);
                Real xy = 0.;
                for (int q = 1; q < lbm3d::d3q19::ndir; ++q)
                  xy += incoming[q] * (cx[q] * cy[q]);
                xy -= m.rho * m.ux * m.uy;
                xy += 0.5 * m.uy * impulse[0];
                Real const values[] = {m.uz,
                                       m.ux * m.ux,
                                       m.uz * m.uz,
                                       m.ux * m.uz,
                                       m.uy * m.uz,
                                       -xy * (tau - 0.5) / effective,
                                       -xy * (effective - tau) / effective};
                for (int component = 0; component < 7; ++component)
                  Gpu::Atomic::Add(data + 7 * j + component, values[component]);
              });
}

// Only reduce wall-normal bins. The two sampled layers carry the signed
// wall stress requested for the following step, before any AA update.
struct Budget {
  Real mass = 0, px = 0, pz = 0, tx = 0, tz = 0;
};
Budget Profile(lbm3d::LBM3D const& solver, int layer, bool print_bins,
               WallIntegral* integral = nullptr, bool stresses = false) {
  auto const& field = solver.DistributionState();
  auto const input = field.const_arrays();
  auto const reader = solver.MakePhysicalPopulationReader();
  auto const& domain = solver.DomainGeometry().Domain();
  int const ny = domain.length(1);
  Real const area = Real(domain.length(0)) * domain.length(2);
  Real const y = (layer - 0.5) * solver.TimeStep();
  constexpr int columns = 9;
  int const extra = columns * ny + (integral ? 4 : 0);
  int const start = integral ? integral->Begin() : 0;
  // Share the physical-state extrema instead of contending on one GPU
  // address and reducing peak speed again across ranks at every sample.
  auto const metrics = lbm3d::ReducePhysicalStateMetrics(solver);
  AMREX_ALWAYS_ASSERT(metrics.Valid() && metrics.max_ma < 0.3);
  Vector<Real> sums(extra + (stresses ? 7 * ny : 0), 0.);
  Gpu::DeviceVector<Real> device(sums.size());
  Gpu::copy(Gpu::hostToDevice, sums.begin(), sums.end(), device.begin());
  auto* data = device.data();
  ParallelFor(field, [=] AMREX_GPU_DEVICE(int local, int i, int j,
                                          int k) noexcept {
    auto const m = reader.ReadMoments(input[local], local, i, j, k);
    Real* row = data + columns * j;
    Real const speed = std::sqrt(m.ux * m.ux + m.uz * m.uz);
    Real factor = 0;
    if (layer > 0 && (j == layer - 1 || j == ny - layer) && speed > 0) {
      auto const wall = lbm3d::SpaldingLaw::Solve(speed, y, nu, m.rho);
      factor = wall.stress_magnitude / speed;
    }
    Real const values[columns] = {m.rho,       m.rho * m.ux,  m.rho * m.uz,
                                  m.ux,        m.uy,          m.ux * m.uy,
                                  m.uy * m.uy, factor * m.ux, factor * m.uz};
    for (int component = 0; component < columns; ++component)
      Gpu::Atomic::Add(row + component, values[component]);
  });
  // Optional output only. The channel has uniform forcing and no sponge.
  // Split the Guo-corrected incoming shear into molecular and SGS parts
  // before plane averaging, since effective tau varies within each plane.
  if (stresses) {
    Real const tau =
        lbm3d::LBM3D::CheckedRelaxationTime(nu, solver.DomainGeometry());
    GpuArray<Real, 3> const impulse{drive * solver.TimeStep(), 0., 0.};
    reader.WithRelaxation(tau, [&](auto relaxation) {
      CollectStresses(solver, reader, relaxation, tau, impulse, data + extra);
    });
  }
  if (integral)
    integral->Collect(data + columns * ny, ny, solver.Step());
  Gpu::copy(Gpu::deviceToHost, device.begin(), device.end(), sums.begin());
  ParallelDescriptor::ReduceRealSum(sums.data(), int(sums.size()));
  for (auto& value : sums)
    value /= area;
  Budget budget;
  Real bulk = 0, variance = 0;
  for (int j = 0; j < ny; ++j) {
    auto const* row = sums.data() + columns * j;
    budget.mass += row[0];
    budget.px += row[1];
    budget.pz += row[2];
    budget.tx += row[7];
    budget.tz += row[8];
    bulk += row[3] / ny;
    variance += (row[6] - row[4] * row[4]) / ny;
    if (stresses && print_bins) {
      auto const* moment = sums.data() + extra + 7 * j;
      Print() << std::setprecision(17) << "SHEAR " << solver.Step() << " " << j
              << " " << moment[0] << " " << moment[1] << " " << moment[2] << " "
              << moment[3] << " " << moment[4] << " " << moment[5] << " "
              << moment[6] << "\n";
    }
    if (print_bins)
      Print() << std::setprecision(14) << "BIN " << solver.Step() << " " << j
              << " " << row[3] << " " << row[4] << " " << row[5] << " "
              << row[6] << " " << row[7] << "\n";
  }
  // The resolved control has no Spalding request. Never report its
  // placeholder BIN column as measured bounce-back stress.
  if (layer == 0) {
    Print() << std::setprecision(14)
            << "CHANNEL_RESOLVED step=" << solver.Step()
            << " peak_Ma=" << metrics.max_ma << " bulk=" << bulk
            << " variance_y=" << variance << " momentum=" << budget.px / ny
            << " min_f=" << metrics.min_f << " rho=" << budget.mass / ny
            << "\n";
    return budget;
  }
  Print() << std::setprecision(14) << "CHANNEL step=" << solver.Step()
          << " peak_Ma=" << metrics.max_ma << " bulk=" << bulk
          << " variance_y=" << variance << " momentum=" << budget.px / ny
          << " momentum_z=" << budget.pz / ny << " stress=" << budget.tx / 2
          << " rho=" << budget.mass / ny << "\n";
  if (integral) {
    auto const* wall = sums.data() + columns * ny;
    Print() << std::setprecision(17) << "CHANNEL_WALL begin=" << start
            << " end=" << solver.Step() << " low_x=" << wall[0]
            << " low_z=" << wall[1] << " high_x=" << wall[2]
            << " high_z=" << wall[3] << " min_f=" << metrics.min_f << "\n";
  }
  return budget;
}

void Run(int layer) {
  int half = 32, steps = 1000, interval = 100;
  bool contract = false, box_mode = false, wide = false;
  bool asymmetric = false, integrate = false;
  ParmParse pp("channel");
  pp.query("half", half);
  pp.query("steps", steps);
  pp.query("interval", interval);
  pp.query("contract", contract);
  pp.query("box_mode", box_mode);
  pp.query("wide", wide);
  pp.query("asymmetric", asymmetric);
  pp.query("integrate_stress", integrate);
  bool stresses = false;
  pp.query("stress_profile", stresses);
  bool mach_audit = false;
  pp.query("mach_audit", mach_audit);
  bool flux_audit = false;
  pp.query("flux_audit", flux_audit);
  AMREX_ALWAYS_ASSERT(!flux_audit || (!contract && integrate && stresses));
  AMREX_ALWAYS_ASSERT(!stresses || !contract);
  AMREX_ALWAYS_ASSERT(!integrate || !contract);
  AMREX_ALWAYS_ASSERT(!contract || (!wide && !box_mode && !asymmetric));
  int const length = wide ? 12 : 6;
  int const span = wide ? 6 : 3;
  AMREX_ALWAYS_ASSERT(half >= 4 && half <= 256 && layer >= 1 && layer <= half &&
                      steps > 0 && interval > 0);
  Box domain(IntVect(0),
             IntVect(length * half - 1, 2 * half - 1, span * half - 1));
  RealBox bounds({0., 0., 0.}, {Real(length), 2., Real(span)});
  Geometry geometry(domain, bounds, 0, Array<int, 3>{1, 0, 1});
  BoxArray boxes(domain);
  boxes.maxSize(contract ? IntVect(6 * half, 1, 3 * half) : IntVect(64));
  DistributionMapping mapping(boxes);
  if (contract) {
    Vector<int> owners(boxes.size());
    for (int index = 0; index < boxes.size(); ++index)
      owners[index] = boxes[index].smallEnd(1) % ParallelDescriptor::NProcs();
    mapping = DistributionMapping(owners);
  }
  lbm3d::CaseDefinition problem;
  problem.boundary.lo[1] = problem.boundary.hi[1] =
      lbm3d::BoundaryCondition::NoSlipWall;
  problem.uniform_body_force.x = drive;
  channel::ChannelProfile const profile{0.088,
                                        0.2,
                                        0.009,
                                        0.009,
                                        0.45,
                                        asymmetric ? 0.002 : 0.,
                                        box_mode ? 0.001 : 0.};
  problem.initial_condition = [=](lbm3d::InitialStateWriter& writer) {
    writer.Fill([=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      if (contract)
        return lbm3d::Moments{1. + 0.001 * j, j < half ? -0.03 : 0.02, 0.,
                              0.01 + 0.001 * j};
      auto const velocity = profile.Velocity(i, j, k, half, length, span);
      return lbm3d::Moments{1., velocity[0], velocity[1], velocity[2]};
    });
  };
  lbm3d::PhysicsParameters physics;
  physics.relaxation.cs = 0.1;
  bool resolved = false;
  pp.query("resolved_control", resolved);
  if (resolved) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !contract && !integrate && !pp.contains("layer"),
        "Resolved control has no wall-law layer, contract or target integral");
    layer = 0;
  } else {
    physics.planar_wall = lbm3d::PlanarWallParameters{layer};
  }
  std::string save, restart;
  pp.query("checkpoint", save);
  pp.query("restart", restart);
  std::string config;
  if (!save.empty() || !restart.empty()) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !contract && integrate && steps % interval == 0 && steps % 2 == 0,
        "Channel checkpoints require integrated stress and an even output "
        "boundary");
    config = channel::Identity(half, layer, wide, box_mode, asymmetric,
                               interval, stresses, nu, drive, physics);
    if (!restart.empty())
      channel::Resume(problem, restart, config, interval, steps);
  }
  lbm3d::LBM3D solver(nu, physics, std::move(problem), geometry,
                      {boxes, mapping});
  solver.InitData();
  std::optional<WallIntegral> integral;
  if (integrate)
    integral.emplace(solver, layer);
  auto before = Profile(solver, layer, false);
  std::optional<channel::FluxAudit> flux;
  if (flux_audit) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        steps - solver.Step() >= 2 && steps - solver.Step() <= 1024,
        "Flux audit requires 2 to 1024 transitions");
    flux.emplace(2 * half);
    flux->Observe(solver, layer, nu, drive);
  }
  Real worst = 0;
  for (int step = solver.Step() + 1; step <= steps; ++step) {
    if (integral)
      integral->Accumulate(solver);
    solver.AdvanceOneStep();
    if (flux)
      flux->Observe(solver, layer, nu, drive);
    if (!contract && step % interval && step != steps) {
      // Optional gap checks keep profile windows and restart identity intact.
      // The normal profile already checks both endpoints.
      if (mach_audit) {
        auto const metrics = lbm3d::ReducePhysicalStateMetrics(solver);
        AMREX_ALWAYS_ASSERT(metrics.Valid() && metrics.max_ma < 0.3);
        Print() << std::setprecision(14) << "CHANNEL_MACH step=" << step
                << " peak_Ma=" << metrics.max_ma << "\n";
      }
      continue;
    }
    auto const after = Profile(solver, layer, !contract,
                               integral ? &*integral : nullptr, stresses);
    if (contract) {
      Real const error =
          std::max({std::abs(after.mass - before.mass),
                    std::abs(after.px - before.px - 2 * drive + before.tx),
                    std::abs(after.pz - before.pz + before.tz)});
      worst = std::max(error, worst);
      AMREX_ALWAYS_ASSERT(error < 5.e-8);
    }
    before = after;
  }
  if (!save.empty())
    channel::Save(solver, save, config);
  Print() << "CHANNEL_OK layer=" << layer << " contract=" << contract
          << " wide=" << wide << " box_mode=" << box_mode
          << " asymmetric=" << asymmetric << " integrate=" << integrate
          << " worst=" << worst << "\n";
}
} // namespace
int main(int argc, char** argv) {
  amrex::Initialize(argc, argv);
  {
    // Share MPI and CUDA startup only. Each layer gets a new solver, initial
    // state and momentum budget. A statistics log must describe one layer.
    amrex::ParmParse pp("channel");
    amrex::Vector<int> layers{1};
    pp.queryarr("layer", layers);
    bool contract = false;
    pp.query("contract", contract);
    AMREX_ALWAYS_ASSERT(!layers.empty() && (contract || layers.size() == 1));
    for (int layer : layers)
      Run(layer);
  }
  amrex::Finalize();
}
