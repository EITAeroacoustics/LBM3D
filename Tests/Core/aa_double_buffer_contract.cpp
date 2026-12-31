#include <CaseData.H>
#include <D3Q19.H>
#include <Distribution.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <bit>
#include <cmath>
#include <cstdint>
#include <utility>

namespace {

constexpr int side = 8;
constexpr int directions = lbm3d::d3q19::ndir;
constexpr int final_step = 1000;

struct Stencil {
  amrex::GpuArray<amrex::Real, directions> weights{};
  amrex::GpuArray<int, directions> cx{};
  amrex::GpuArray<int, directions> cy{};
  amrex::GpuArray<int, directions> cz{};
  amrex::GpuArray<int, directions> opposite{};
};

AMREX_GPU_DEVICE bool DifferentBits(lbm3d::Population left,
                                    lbm3d::Population right) noexcept {
#if LBM_DISTRIBUTION_FP32
  using Bits = std::uint32_t;
#else
  using Bits = std::uint64_t;
#endif
  return std::bit_cast<Bits>(left) != std::bit_cast<Bits>(right);
}

Stencil MakeStencil() {
  Stencil stencil;
  for (int q = 0; q < directions; ++q) {
    stencil.weights[q] = amrex::Real(lbm3d::d3q19::weight_numerators[q]) /
                         amrex::Real(lbm3d::d3q19::weight_denominator);
    stencil.cx[q] = lbm3d::d3q19::cx[q];
    stencil.cy[q] = lbm3d::d3q19::cy[q];
    stencil.cz[q] = lbm3d::d3q19::cz[q];
    stencil.opposite[q] = lbm3d::d3q19::opposite[q];
  }
  return stencil;
}

AMREX_GPU_DEVICE lbm3d::MacroscopicState InitialMacro(int i, int j,
                                                      int k) noexcept {
  amrex::Real const rho =
      1.0 + 0.002 * (i - 3) + 0.001 * (j - 3) - 0.0015 * (k - 3);
  amrex::Real const ux = 0.012 * (j - 3) / side;
  amrex::Real const uy = -0.01 * (k - 3) / side;
  amrex::Real const uz = 0.008 * (i - 3) / side;
  return {rho, ux, uy, uz};
}

AMREX_GPU_DEVICE amrex::Real
ReferenceEquilibrium(amrex::Real weight, int cx, int cy, int cz,
                     lbm3d::MacroscopicState macro) noexcept {
  amrex::Real const cu = cx * macro.ux + cy * macro.uy + cz * macro.uz;
  amrex::Real const speed_squared =
      macro.ux * macro.ux + macro.uy * macro.uy + macro.uz * macro.uz;
  return weight * macro.rho *
         (1.0 + 3.0 * cu + 4.5 * cu * cu + 4.5 * cu * cu * cu -
          1.5 * speed_squared - 4.5 * speed_squared * cu);
}

AMREX_GPU_DEVICE amrex::Real ReferenceDecode(lbm3d::Population stored,
                                             amrex::Real weight) noexcept {
#if LBM_DISTRIBUTION_FP32
  return static_cast<amrex::Real>(stored) + weight;
#else
  (void)weight;
  return stored;
#endif
}

AMREX_GPU_DEVICE lbm3d::Population
ReferenceEncode(amrex::Real physical, amrex::Real weight) noexcept {
#if LBM_DISTRIBUTION_FP32
  return static_cast<lbm3d::Population>(physical - weight);
#else
  (void)weight;
  return physical;
#endif
}

void InitializeReference(lbm3d::DistributionFab& field,
                         Stencil const& stencil) {
  auto const weights = stencil.weights;
  auto const cx = stencil.cx;
  auto const cy = stencil.cy;
  auto const cz = stencil.cz;
  for (amrex::MFIter mfi(field, false); mfi.isValid(); ++mfi) {
    auto const output = field[mfi].array();
    amrex::ParallelFor(
        mfi.validbox(), directions,
        [=] AMREX_GPU_DEVICE(int i, int j, int k, int q) noexcept {
          auto const macro = InitialMacro(i, j, k);
          amrex::Real const equilibrium =
              ReferenceEquilibrium(weights[q], cx[q], cy[q], cz[q], macro);
          output(i, j, k, q) = ReferenceEncode(equilibrium, weights[q]);
        });
  }
  amrex::Gpu::streamSynchronize();
}

void AdvanceReference(lbm3d::DistributionFab const& current,
                      lbm3d::DistributionFab& next, amrex::Real tau,
                      Stencil const& stencil) {
  auto const weights = stencil.weights;
  auto const cx = stencil.cx;
  auto const cy = stencil.cy;
  auto const cz = stencil.cz;
  for (amrex::MFIter mfi(next, false); mfi.isValid(); ++mfi) {
    auto const old = current[mfi].const_array();
    auto const output = next[mfi].array();
    amrex::ParallelFor(
        mfi.validbox(), directions,
        [=] AMREX_GPU_DEVICE(int i, int j, int k, int q) noexcept {
          // Canonical double buffer: each target population is owned by one
          // thread, which collides its periodic upstream source cell.
          int const sx = (i - cx[q] + side) % side;
          int const sy = (j - cy[q] + side) % side;
          int const sz = (k - cz[q] + side) % side;
          amrex::Real incoming[directions];
          for (int p = 0; p < directions; ++p) {
            incoming[p] = ReferenceDecode(old(sx, sy, sz, p), weights[p]);
          }
          amrex::Real rho = 0.0;
          amrex::Real mx = 0.0;
          amrex::Real my = 0.0;
          amrex::Real mz = 0.0;
          for (int p = 0; p < directions; ++p) {
            rho += incoming[p];
            mx += cx[p] * incoming[p];
            my += cy[p] * incoming[p];
            mz += cz[p] * incoming[p];
          }
          lbm3d::MacroscopicState const macro{rho, mx / rho, my / rho,
                                              mz / rho};
          amrex::Real const equilibrium =
              ReferenceEquilibrium(weights[q], cx[q], cy[q], cz[q], macro);
          amrex::Real const collided =
              incoming[q] - (incoming[q] - equilibrium) / tau;
          output(i, j, k, q) = ReferenceEncode(collided, weights[q]);
        });
  }
  amrex::Gpu::streamSynchronize();
}

// Sample the same FP64 postcollision values used by IBM before AA overwrites
// its inputs. Stream them to canonical targets and compare after encoding.
template <bool Forced, typename Relaxation>
void SampleNext(lbm3d::LBM3D const& solver, lbm3d::DistributionFab& next,
                Stencil const& stencil, Relaxation relaxation) {
  auto const reader = solver.MakePhysicalPopulationReader();
  auto const stored = solver.DistributionState().const_arrays();
  for (amrex::MFIter mfi(next, false); mfi.isValid(); ++mfi) {
    auto const output = next[mfi].array();
    int const box = mfi.LocalIndex();
    amrex::ParallelFor(mfi.validbox(),
                       [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                         amrex::Real values[directions];
                         reader.ReadPostCollisionCell<Forced>(
                             stored[box], box, i, j, k, relaxation, values);
                         for (int q = 0; q < directions; ++q) {
                           output((i + stencil.cx[q] + side) % side,
                                  (j + stencil.cy[q] + side) % side,
                                  (k + stencil.cz[q] + side) % side, q) =
                               ReferenceEncode(values[q], stencil.weights[q]);
                         }
                       });
  }
  amrex::Gpu::streamSynchronize();
}

amrex::Long CountMismatches(lbm3d::LBM3D const& solver,
                            lbm3d::DistributionFab const& reference,
                            Stencil const& stencil) {
  auto const stored = solver.DistributionState().const_arrays();
  auto const expected = reference.const_arrays();
  auto const cx = stencil.cx;
  auto const cy = stencil.cy;
  auto const cz = stencil.cz;
  auto const opposite = stencil.opposite;
  bool const odd = solver.Step() % 2 != 0;
  return amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Long>{},
      solver.DistributionState(), amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Long> {
        amrex::Long mismatches = 0;
        for (int q = 0; q < directions; ++q) {
          int const sx = (i - cx[q] + side) % side;
          int const sy = (j - cy[q] + side) % side;
          int const sz = (k - cz[q] + side) % side;
          lbm3d::Population const actual =
              odd ? stored[box](sx, sy, sz, opposite[q])
                  : stored[box](i, j, k, q);
          mismatches += DifferentBits(actual, expected[box](i, j, k, q));
        }
        return {mismatches};
      });
}

void CheckReference(lbm3d::LBM3D const& solver,
                    lbm3d::DistributionFab const& reference,
                    Stencil const& stencil) {
  amrex::Long const mismatches = CountMismatches(solver, reference, stencil);
  amrex::Print() << "AA_DOUBLE_BUFFER step=" << solver.Step()
                 << " mismatches=" << mismatches << '\n';
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      mismatches == 0,
      "AA storage differs from the canonical double-buffer reference.");
}

lbm3d::CaseDefinition MakeCase() {
  lbm3d::CaseDefinition definition;
  definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
    writer.Fill([] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      return InitialMacro(i, j, k);
    });
  };
  return definition;
}

// Periodic unit cells with dt=1. The prescribed initial shear has zero
// mean. The volume-mean physical momentum must gain exactly one impulse
// per step, including at the transition between AA phases.
void CheckForcedMomentum(lbm3d::LBM3D const& solver) {
  using amrex::Real;
  using Sum = amrex::ReduceOpSum;
  auto const& distribution = solver.DistributionState();
  auto const arrays = distribution.const_arrays();
  auto const reader = solver.MakePhysicalPopulationReader();
  auto const totals = amrex::ParReduce(
      amrex::TypeList<Sum, Sum, Sum, Sum>{},
      amrex::TypeList<Real, Real, Real, Real>{}, distribution,
      amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j, int k) noexcept
          -> amrex::GpuTuple<Real, Real, Real, Real> {
        auto const moment = reader.ReadMoments(arrays[box], box, i, j, k);
        return {moment.rho, moment.rho * moment.ux, moment.rho * moment.uy,
                moment.rho * moment.uz};
      });
  constexpr Real cells = side * side * side;
  constexpr Real tolerance = 5.e-9;
  int const step = solver.Step();
  AMREX_ALWAYS_ASSERT(std::abs(amrex::get<0>(totals) / cells - 1) < tolerance);
  AMREX_ALWAYS_ASSERT(std::abs(amrex::get<1>(totals) / cells - step * 2.e-5) <
                      tolerance);
  AMREX_ALWAYS_ASSERT(std::abs(amrex::get<2>(totals) / cells + step * 1.e-5) <
                      tolerance);
  AMREX_ALWAYS_ASSERT(std::abs(amrex::get<3>(totals) / cells - step * 0.5e-5) <
                      tolerance);
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        amrex::ParallelDescriptor::NProcs() == 1,
        "AA double-buffer reference runs on one MPI rank.");
    int core_only = 0;
    amrex::ParmParse("test").query("core_only", core_only);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(core_only == 0 || core_only == 1,
                                     "test.core_only must be 0 or 1.");
    amrex::Box const domain(amrex::IntVect(0), amrex::IntVect(side - 1));
    amrex::RealBox const bounds(
        {0.0, 0.0, 0.0},
        {amrex::Real(side), amrex::Real(side), amrex::Real(side)});
    amrex::Array<int, 3> const periodic{1, 1, 1};
    amrex::Geometry const geometry(domain, bounds, 0, periodic);
    amrex::BoxArray const boxes(domain);
    amrex::DistributionMapping const mapping(boxes);
    lbm3d::GridLayout layout{boxes, mapping, true};
    lbm3d::LBM3D solver(0.06, {}, MakeCase(), geometry, std::move(layout));
    solver.InitData();

    lbm3d::DistributionFab first(boxes, mapping, directions, 0);
    lbm3d::DistributionFab second(boxes, mapping, directions, 0);
    auto* current = &first;
    auto* next = &second;
    Stencil const stencil = MakeStencil();
    InitializeReference(*current, stencil);
    CheckReference(solver, *current, stencil);
    for (int step = 1; step <= final_step; ++step) {
      solver.AdvanceOneStep();
      AdvanceReference(*current, *next, solver.RelaxationTime(), stencil);
      std::swap(current, next);
      if (step == 1 || step == 2 || step == 10 || step == 100 ||
          step == final_step) {
        CheckReference(solver, *current, stencil);
      }
    }

    // Keep both forcing profiles in core runs without activating LES.
    amrex::Real const momentum_cs = core_only ? 0.0 : 0.1;
    for (amrex::Real amplitude : {0.0, 0.01}) {
      lbm3d::CaseDefinition definition;
      definition.uniform_body_force = {2.e-5, -1.e-5, 0.5e-5};
      definition.initial_condition = [=](lbm3d::InitialStateWriter& writer) {
        writer.Fill([=] AMREX_GPU_DEVICE(int, int j, int) noexcept {
          return lbm3d::MacroscopicState{
              1.0, j < side / 2 ? amplitude : -amplitude, 0, 0};
        });
      };
      lbm3d::PhysicsParameters physics;
      physics.relaxation.cs = momentum_cs;
      lbm3d::LBM3D forced_solver(0.06, physics, std::move(definition), geometry,
                                 lbm3d::GridLayout{boxes, mapping, true});
      forced_solver.InitData();
      CheckForcedMomentum(forced_solver);
      for (int step = 1; step <= 32; ++step) {
        forced_solver.AdvanceOneStep();
        CheckForcedMomentum(forced_solver);
      }
      amrex::Print() << "AA_MOMENTUM shear_amplitude=" << amplitude
                     << " cs=" << momentum_cs << " steps=32 passed\n";
    }
    for (double cs : {0.0, 0.1}) {
      if (core_only && cs > 0)
        continue;
      for (bool forced : {false, true}) {
        auto definition = MakeCase();
        if (forced) {
          definition.uniform_body_force = {2.e-5, -1.e-5, 0.5e-5};
        }
        lbm3d::PhysicsParameters physics;
        physics.relaxation.cs = cs;
        lbm3d::LBM3D sampled(0.06, physics, std::move(definition), geometry,
                             lbm3d::GridLayout{boxes, mapping, true});
        sampled.InitData();
        for (int step = 0; step < 2; ++step) {
          sampled.MakePhysicalPopulationReader().WithRelaxation(
              sampled.RelaxationTime(), [&](auto relaxation) {
                if (forced)
                  SampleNext<true>(sampled, first, stencil, relaxation);
                else
                  SampleNext<false>(sampled, first, stencil, relaxation);
              });
          sampled.AdvanceOneStep();
          AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
              CountMismatches(sampled, first, stencil) == 0,
              "Postcollision samples differ from AA after streaming.");
        }
        amrex::Print() << "AA_SAMPLING forced=" << forced << " cs=" << cs
                       << " steps=1,2 mismatches=0\n";
      }
    }
  }
  amrex::Finalize();
}
