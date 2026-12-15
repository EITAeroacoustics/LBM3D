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
      : m_distance((layer - .5) * solver.TimeStep()) {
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

// Only reduce wall-normal bins. The two sampled layers carry the signed
// wall stress requested for the following step, before any AA update.
struct Budget {
  Real mass = 0, px = 0, pz = 0, tx = 0, tz = 0;
};
Budget Profile(lbm3d::LBM3D const& solver, int layer, bool print_bins,
               WallIntegral* integral = nullptr, Real min_f = 0.) {
  auto const& field = solver.DistributionState();
  auto const input = field.const_arrays();
  auto const reader = solver.MakePhysicalPopulationReader();
  auto const& domain = solver.DomainGeometry().Domain();
  int const ny = domain.length(1);
  Real const area = Real(domain.length(0)) * domain.length(2);
  Real const y = (layer - 0.5) * solver.TimeStep();
  constexpr int columns = 9;
  int const start = integral ? integral->Begin() : 0;
  Vector<Real> sums(columns * ny + (integral ? 4 : 0) + 1, 0.);
  int const peak_index = int(sums.size()) - 1;
  Gpu::DeviceVector<Real> device(sums.size());
  Gpu::copy(Gpu::hostToDevice, sums.begin(), sums.end(), device.begin());
  auto* data = device.data();
  ParallelFor(field, [=] AMREX_GPU_DEVICE(int local, int i, int j,
                                          int k) noexcept {
    auto const m = reader.ReadMoments(input[local], local, i, j, k);
    Real* row = data + columns * j;
    Real const speed = std::sqrt(m.ux * m.ux + m.uz * m.uz);
    Real factor = 0;
    if ((j == layer - 1 || j == ny - layer) && speed > 0) {
      auto const wall = lbm3d::SpaldingLaw::Solve(speed, y, nu, m.rho);
      factor = wall.stress_magnitude / speed;
    }
    Gpu::Atomic::Max(data + peak_index, speed * speed + m.uy * m.uy);
    Real const values[columns] = {m.rho,       m.rho * m.ux,  m.rho * m.uz,
                                  m.ux,        m.uy,          m.ux * m.uy,
                                  m.uy * m.uy, factor * m.ux, factor * m.uz};
    for (int component = 0; component < columns; ++component)
      Gpu::Atomic::Add(row + component, values[component]);
  });
  if (integral)
    integral->Collect(data + columns * ny, ny, solver.Step());
  Gpu::copy(Gpu::deviceToHost, device.begin(), device.end(), sums.begin());
  Real peak = sums.back();
  sums.pop_back();
  ParallelDescriptor::ReduceRealMax(peak);
  AMREX_ALWAYS_ASSERT(3 * peak < 0.09);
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
    if (print_bins)
      Print() << std::setprecision(14) << "BIN " << solver.Step() << " " << j
              << " " << row[3] << " " << row[4] << " " << row[5] << " "
              << row[6] << " " << row[7] << "\n";
  }
  Print() << std::setprecision(14) << "CHANNEL step=" << solver.Step()
          << " peak_Ma=" << std::sqrt(3 * peak) << " bulk=" << bulk
          << " variance_y=" << variance << " momentum=" << budget.px / ny
          << " momentum_z=" << budget.pz / ny << " stress=" << budget.tx / 2
          << " rho=" << budget.mass / ny << "\n";
  if (integral) {
    auto const* wall = sums.data() + columns * ny;
    Print() << std::setprecision(17) << "CHANNEL_WALL begin=" << start
            << " end=" << solver.Step() << " low_x=" << wall[0]
            << " low_z=" << wall[1] << " high_x=" << wall[2]
            << " high_z=" << wall[3] << " min_f=" << min_f << "\n";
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
  problem.initial_condition = [=](lbm3d::InitialStateWriter& writer) {
    writer.Fill([=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      Real const x = (i + 0.5) / half, z = (k + 0.5) / half,
                 y = (j + 0.5) / half;
      if (contract)
        return lbm3d::Moments{1. + 0.001 * j, j < half ? -0.03 : 0.02, 0.,
                              0.01 + 0.001 * j};
      // Periodic streamwise rolls from a stream function; fixed phases.
      constexpr Real pi = 3.141592653589793;
      Real const phase = 2 * pi * z + 0.45 * std::sin(2 * pi * x / 3);
      Real const envelope = std::sin(pi * y / 2);
      Real const mean = 0.088 * std::pow(y * (2 - y), 0.2);
      Real streak = 0.009 * std::cos(4 * pi * z) * envelope;
      // A streamwise perturbation independent of x preserves divergence
      // and has zero spanwise mean. Break the wall-exchange symmetry.
      if (asymmetric)
        streak += 0.002 * envelope * y * std::sin(2 * pi * z / span);
      Real uy = 0.009 * std::cos(phase) * envelope * envelope;
      Real uz = -0.00225 * std::sin(phase) * std::sin(pi * y);
      // A divergence-free mode with the full periods breaks the exact
      // translation symmetry of a tiled initial field on wider domains.
      if (box_mode) {
        Real const wave = 2 * pi * (z / span + x / length);
        uy += 0.001 * std::cos(wave) * envelope * envelope;
        uz -= 0.00025 * span * std::sin(wave) * std::sin(pi * y);
      }
      return lbm3d::Moments{1., mean + streak, uy, uz};
    });
  };
  lbm3d::LBM3D solver(nu, std::move(problem), geometry, {boxes, mapping}, 0.1,
                      layer);
  solver.InitData();
  std::optional<WallIntegral> integral;
  if (integrate)
    integral.emplace(solver, layer);
  auto before = Profile(solver, layer, false);
  Real worst = 0;
  for (int step = 1; step <= steps; ++step) {
    if (integral)
      integral->Accumulate(solver);
    solver.AdvanceOneStep();
    if (!contract && step % interval && step != steps)
      continue;
    auto const metrics = lbm3d::ReducePhysicalStateMetrics(solver);
    AMREX_ALWAYS_ASSERT(metrics.Valid());
    auto const after = Profile(solver, layer, !contract,
                               integral ? &*integral : nullptr, metrics.min_f);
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
