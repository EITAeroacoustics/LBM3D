// Read-only traces at the flat portion of the CF04 shear interface.
#include <CoarseFineInterface.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>

#include <array>
#include <iomanip>
#include <iostream>

namespace {
using namespace amrex;
using namespace lbm3d;
constexpr int directions = d3q19::ndir;

CaseDefinition Shear(Real speed) {
  CaseDefinition definition;
  definition.initial_condition = [speed](InitialStateWriter& writer) {
    Real const dx = writer.Geom().CellSize(0);
    writer.Fill([=] AMREX_GPU_DEVICE(int i, int, int) noexcept {
      return Moments{1, speed, 0.0005 * ((i + 0.5) * dx - 40), 0};
    });
  };
  return definition;
}

Geometry Domain(int width) {
  return Geometry(Box(IntVect(0), IntVect(width - 1)),
                  RealBox({0., 0., 0.}, {96., 96., 96.}), 0,
                  Array<int, 3>{1, 1, 1});
}

GridLayout Layout(Box const& patch, bool full) {
  BoxArray boxes(patch);
  boxes.maxSize(48);
  return {boxes, DistributionMapping(boxes), full};
}

// Each cell contributes once. Record physical incoming, equilibrium and
// recomputed BGK outgoing before the next collision, never raw AA slots.
template <typename Relaxation>
void TraceWithRelaxation(LBM3D const& solver, char mode, int first, Real nu,
                         Real speed, Relaxation relaxation) {
  if (solver.Time() < 19)
    return;
  constexpr int stride = 3 * directions + 1;
  constexpr int size = 2 * stride;
  std::array<Real, size> host{};
  Gpu::DeviceVector<Real> device(size);
  Gpu::copy(Gpu::hostToDevice, host.begin(), host.end(), device.begin());
  Real* data = device.data();
  auto const reader = solver.MakePhysicalPopulationReader();
  auto const& state = solver.DistributionState();
  int const mid = solver.DomainGeometry().Domain().length(0) / 2;
  Box const line(IntVect(first, mid, mid), IntVect(first + 1, mid, mid));
  GpuArray<int, directions> cx{}, cy{}, cz{};
  GpuArray<Real, directions> weights{};
  for (int q = 0; q < directions; ++q) {
    cx[q] = d3q19::cx[q];
    cy[q] = d3q19::cy[q];
    cz[q] = d3q19::cz[q];
    weights[q] = Real(d3q19::weight_numerators[q]) / d3q19::weight_denominator;
  }
  for (MFIter mfi(state, false); mfi.isValid(); ++mfi) {
    Box const part = line & mfi.validbox();
    if (!part.ok())
      continue;
    auto const stored = state.const_array(mfi);
    int const local = state.localindex(mfi.index());
    ParallelFor(part, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      Real* row = data + (i - first) * stride;
      reader.ReadCell(stored, i, j, k, row);
      auto const m = reader.MomentsFrom(row, local, i, j, k);
      for (int q = 0; q < directions; ++q)
        row[directions + q] = Equilibrium(weights[q], cx[q], cy[q], cz[q],
                                          m.rho, m.ux, m.uy, m.uz);
      reader.ReadPostCollisionCell<false>(stored, local, i, j, k, relaxation,
                                          row + 2 * directions);
      row[3 * directions] = 1;
    });
  }
  Gpu::streamSynchronizeAll();
  Gpu::copy(Gpu::deviceToHost, device.begin(), device.end(), host.begin());
  ParallelDescriptor::ReduceRealSum(host.data(), size);
  if (!ParallelDescriptor::IOProcessor())
    return;
  for (int offset = 0; offset < 2; ++offset) {
    auto const* row = host.data() + stride * offset;
    AMREX_ALWAYS_ASSERT(row[stride - 1] == 1);
    std::cout << std::setprecision(17) << "CF_STRESS " << nu << " " << speed
              << " " << mode << " " << solver.Step() << " " << first + offset
              << " " << solver.RelaxationTime();
    for (int j = 0; j < stride - 1; ++j)
      std::cout << " " << row[j];
    std::cout << '\n';
  }
}

void Trace(LBM3D const& solver, char mode, int first, Real nu, Real speed) {
  solver.MakePhysicalPopulationReader().WithRelaxation(
      solver.RelaxationTime(), [&](auto relaxation) {
        TraceWithRelaxation(solver, mode, first, nu, speed, relaxation);
      });
}

void Study(Real nu, Real speed) {
  auto const parent = Domain(96);
  auto const child = Domain(192);
  {
    LBM3D uniform(nu, {}, Shear(speed), child, Layout(child.Domain(), true));
    uniform.InitData();
    while (uniform.Step() < 68) {
      uniform.AdvanceOneStep();
      Trace(uniform, 'U', 79, nu, speed);
    }
  }
  Box const covered(IntVect(40, 4, 4), IntVect(79, 91, 91));
  auto patch = Layout(amrex::refine(covered, 2), false);
  auto footprint = patch.boxes;
  footprint.coarsen(2);
  LBM3D coarse(nu, {}, Shear(speed), parent, Layout(parent.Domain(), true));
  LBM3D fine(nu, {}, Shear(speed), child, std::move(patch));
  coarse.InitData();
  fine.InitData();
  CoarseFineInterface interface(coarse, fine, footprint);
  // Mirror FixedHierarchyDriver::AdvanceLevel to expose the half-step.
  while (coarse.Step() < 34) {
    interface.BeginCoarseStep();
    coarse.AdvanceOneStep();
    interface.SaveCoarseNew();
    fine.AdvanceOneStep();
    interface.FillFineHalfStep();
    Trace(fine, 'F', 80, nu, speed);
    fine.AdvanceOneStep();
    interface.FillFineFullStep();
    interface.RestrictFineToCoarse();
    Trace(fine, 'F', 80, nu, speed);
    Trace(coarse, 'C', 38, nu, speed);
  }
}
} // namespace

int main(int argc, char** argv) {
  amrex::Initialize(argc, argv);
  for (Real nu : {0.03, 0.06, 1. / 12, 0.12, 1. / 6})
    Study(nu, 0);
  Study(0.06, 0.04);
  amrex::Finalize();
}
