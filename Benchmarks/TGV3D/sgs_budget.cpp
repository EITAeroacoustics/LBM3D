// Single GPU, periodic TGV. Sample incoming physical populations at fixed t*.
#include "TaylorGreenVortex.H"
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <PhysicalPopulations.H>
#include <AMReX.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParmParse.H>
#include <iomanip>
#include <iostream>

namespace {
using namespace amrex;
using namespace lbm3d;
constexpr Real speed = 0.04, nu = speed / 1600;
constexpr int directions = d3q19::ndir;

template <class Relaxation>
void Budget(LBM3D const& solver, Relaxation relaxation) {
  auto const reader = solver.MakePhysicalPopulationReader();
  auto const& state = solver.DistributionState();
  auto const fields = state.const_arrays();
  Real const dx = solver.DomainGeometry().CellSize(0);
  Real const tau0 = solver.RelaxationTime();
  GpuArray<int, directions> cx{}, cy{}, cz{};
  GpuArray<Real, directions> weights{};
  for (int q = 0; q < directions; ++q) {
    cx[q] = d3q19::cx[q];
    cy[q] = d3q19::cy[q];
    cz[q] = d3q19::cz[q];
    weights[q] = Real(d3q19::weight_numerators[q]) / d3q19::weight_denominator;
  }
  auto const result = ParReduce(
      TypeList<ReduceOpSum, ReduceOpSum, ReduceOpSum>{},
      TypeList<Real, Real, Real>{}, state, IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> GpuTuple<Real, Real, Real> {
        Real incoming[directions];
        reader.ReadCell(fields[box], i, j, k, incoming);
        auto const m = reader.MomentsFrom(incoming, box, i, j, k);
        Real const tau = relaxation.template EffectiveTau<false>(
            incoming, m, &cx[0], &cy[0], &cz[0], {});
        // Reconstruct strain independently from f - feq, including both
        // off-diagonal entries. In these units the lattice time step equals dx.
        Real xx = 0, yy = 0, zz = 0, xy = 0, xz = 0, yz = 0;
        for (int q = 1; q < directions; ++q) {
          Real const diff =
              incoming[q] - Equilibrium(weights[q], cx[q], cy[q], cz[q], m.rho,
                                        m.ux, m.uy, m.uz);
          xx += diff * cx[q] * cx[q];
          yy += diff * cy[q] * cy[q];
          zz += diff * cz[q] * cz[q];
          xy += diff * cx[q] * cy[q];
          xz += diff * cx[q] * cz[q];
          yz += diff * cy[q] * cz[q];
        }
        Real const scale = 1.5 / (m.rho * tau * dx);
        Real const strain2 =
            2 * scale * scale *
            (xx * xx + yy * yy + zz * zz + 2 * (xy * xy + xz * xz + yz * yz));
        Real const eddy = (tau - tau0) * dx / 3;
        return {0.5 * m.rho * (m.ux * m.ux + m.uy * m.uy + m.uz * m.uz),
                m.rho * nu * strain2, m.rho * eddy * strain2};
      });
  Real const norm =
      1. / (solver.DomainGeometry().Domain().numPts() * speed * speed);
  std::cout << std::setprecision(16) << "budget " << solver.Step() << " "
            << solver.Time() * speed << " " << get<0>(result) * norm << " "
            << get<1>(result) * norm / speed << " "
            << get<2>(result) * norm / speed << '\n';
}

void Run() {
  AMREX_ALWAYS_ASSERT(ParallelDescriptor::NProcs() == 1);
  int cells = 128;
  PhysicsParameters physics;
  ParmParse inputs("tgv");
  inputs.get("cells", cells);
  inputs.get("cs", physics.relaxation.cs);
  AMREX_ALWAYS_ASSERT(cells > 0 && physics.relaxation.Valid());
  Real const length = 2 * Math::pi<Real>();
  Geometry geometry(Box(IntVect(0), IntVect(cells - 1)),
                    RealBox({0., 0., 0.}, {length, length, length}), 0,
                    Array<int, 3>{1, 1, 1});
  BoxArray boxes(geometry.Domain());
  boxes.maxSize(64);
  CaseDefinition definition;
  definition.initial_condition = [](InitialStateWriter& writer) {
    auto const lo = writer.Geom().ProbLoArray();
    auto const hi = writer.Geom().ProbHiArray();
    auto const dx = writer.Geom().CellSizeArray();
    writer.Fill([=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      return tgv3d::InitializeCell(i, j, k, {lo[0], lo[1], lo[2]},
                                   {hi[0], hi[1], hi[2]}, {dx[0], dx[1], dx[2]},
                                   speed);
    });
  };
  LBM3D solver(nu, physics, definition, geometry,
               {boxes, DistributionMapping(boxes), true});
  solver.InitData();
  for (int sample = 1; sample <= 20; ++sample) {
    int const step = std::lround(0.5 * sample / (speed * geometry.CellSize(0)));
    while (solver.Step() < step)
      solver.AdvanceOneStep();
    solver.MakePhysicalPopulationReader().WithRelaxation(
        solver.RelaxationTime(),
        [&](auto relaxation) { Budget(solver, relaxation); });
  }
}
} // namespace
int main(int argc, char** argv) {
  amrex::Initialize(argc, argv);
  Run();
  amrex::Finalize();
}
