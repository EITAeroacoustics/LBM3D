#include <Collision.H>
#include <D3Q19.H>
#include <Distribution.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <Moments.H>

#include <AMReX.H>
#include <AMReX_AmrMesh.H>
#include <AMReX_BoxArray.H>
#include <AMReX_DistributionMapping.H>
#include <AMReX_Geometry.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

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
  return __float_as_uint(left) != __float_as_uint(right);
#else
  return __double_as_longlong(left) != __double_as_longlong(right);
#endif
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

void AdvanceReference(lbm3d::DistributionFab const& current,
                      lbm3d::DistributionFab& next, amrex::Real tau,
                      Stencil const& stencil) {
  auto const weights = stencil.weights;
  auto const cx = stencil.cx;
  auto const cy = stencil.cy;
  auto const cz = stencil.cz;
  amrex::GpuArray<amrex::Real, 3> const zero_force{};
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
            incoming[p] =
                lbm3d::DecodePopulation(old(sx, sy, sz, p), weights[p]);
          }
          auto const moments = lbm3d::ComputeMoments(incoming, cx, cy, cz);
          auto const collided = lbm3d::PostCollisionPopulation<false>(
              incoming[q], weights[q], cx[q], cy[q], cz[q], moments, tau,
              zero_force);
          output(i, j, k, q) = lbm3d::EncodePopulation(collided, weights[q]);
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
      amrex::Real const rho =
          1.0 + 0.002 * (i - 3) + 0.001 * (j - 3) - 0.0015 * (k - 3);
      amrex::Real const ux = 0.012 * (j - 3) / side;
      amrex::Real const uy = -0.01 * (k - 3) / side;
      amrex::Real const uz = 0.008 * (i - 3) / side;
      return lbm3d::MacroscopicState{rho, ux, uy, uz};
    });
  };
  return definition;
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        amrex::ParallelDescriptor::NProcs() == 1,
        "AA double-buffer reference runs on one MPI rank.");
    amrex::Box const domain(amrex::IntVect(0), amrex::IntVect(side - 1));
    amrex::RealBox const bounds(
        {0.0, 0.0, 0.0},
        {amrex::Real(side), amrex::Real(side), amrex::Real(side)});
    amrex::Array<int, 3> const periodic{1, 1, 1};
    amrex::Geometry const geometry(domain, bounds, 0, periodic);
    amrex::BoxArray const boxes(domain);
    amrex::DistributionMapping const mapping(boxes);
    amrex::AmrInfo mesh_info;
    mesh_info.blocking_factor = {amrex::IntVect(side)};
    mesh_info.max_grid_size = {amrex::IntVect(side)};
    lbm3d::GridLayout layout{boxes, mapping, true};
    lbm3d::LBM3D solver(0.06, MakeCase(), geometry, mesh_info,
                        std::move(layout));
    solver.InitData();

    lbm3d::DistributionFab first(boxes, mapping, directions, 0);
    lbm3d::DistributionFab second(boxes, mapping, directions, 0);
    first.ParallelCopy(solver.DistributionState(), 0, 0, directions, 0, 0);
    amrex::Gpu::streamSynchronize();
    auto* current = &first;
    auto* next = &second;
    Stencil const stencil = MakeStencil();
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
  }
  amrex::Finalize();
}
