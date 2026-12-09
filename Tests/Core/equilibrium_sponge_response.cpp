#include "TestMesh.H"

#include <CaseData.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>

namespace {

lbm3d::CaseDefinition PulseCase() {
  lbm3d::CaseDefinition definition;
  definition.boundary.lo[0] = lbm3d::BoundaryCondition::VelocityInlet;
  definition.boundary.hi[0] = lbm3d::BoundaryCondition::PressureOutlet;
  definition.boundary.inlet_sponge_width_cells = 12;
  definition.boundary.outlet_sponge_width_cells = 12;
  definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
    writer.Fill([] AMREX_GPU_DEVICE(int i, int, int) noexcept {
      amrex::Real const displacement = amrex::Real(i - 52) / 3.0;
      return lbm3d::MacroscopicState{
          1.0 + 1.e-3 * std::exp(-displacement * displacement), 0.0, 0.0, 0.0};
    });
  };
  return definition;
}

lbm3d::CaseDefinition OutgoingWaveCase() {
  lbm3d::CaseDefinition definition;
  definition.boundary.lo[0] = lbm3d::BoundaryCondition::VelocityInlet;
  definition.boundary.hi[0] = lbm3d::BoundaryCondition::PressureOutlet;
  definition.boundary.inlet_sponge_width_cells = 12;
  definition.boundary.outlet_sponge_width_cells = 12;
  definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
    writer.Fill([] AMREX_GPU_DEVICE(int i, int, int) noexcept {
      amrex::Real const displacement = amrex::Real(i - 32) / 4.0;
      amrex::Real const density_change =
          1.e-3 * std::exp(-displacement * displacement);
      constexpr amrex::Real sound_speed = 0.5773502691896257645;
      return lbm3d::MacroscopicState{1.0 + density_change,
                                     sound_speed * density_change, 0.0, 0.0};
    });
  };
  return definition;
}

amrex::Real ProbeDensity(lbm3d::LBM3D const& solver, int x) {
  auto const& distribution = solver.DistributionState();
  auto const arrays = distribution.const_arrays();
  auto const physical = solver.MakePhysicalPopulationReader();
  amrex::Real density_change = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Real>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Real> {
        return {i == x ? physical.ReadMoments(arrays[box], i, j, k).rho - 1.0
                       : 0.0};
      });
  amrex::ParallelDescriptor::ReduceRealSum(density_change);
  auto const domain = solver.DomainGeometry().Domain();
  return density_change / amrex::Real(domain.length(1) * domain.length(2));
}

amrex::Real MaximumStoredDifference(lbm3d::LBM3D const& reference,
                                    lbm3d::LBM3D const& damped) {
  auto const& first = reference.DistributionState();
  auto const first_arrays = first.const_arrays();
  auto const second_arrays = damped.DistributionState().const_arrays();
  amrex::Real difference = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpMax>{}, amrex::TypeList<amrex::Real>{},
      first, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Real> {
        amrex::Real maximum = 0.0;
        for (int q = 0; q < lbm3d::d3q19::ndir; ++q) {
          amrex::Real delta = amrex::Real(first_arrays[box](i, j, k, q)) -
                              amrex::Real(second_arrays[box](i, j, k, q));
          if (delta < 0.0) {
            delta = -delta;
          }
          maximum = delta > maximum ? delta : maximum;
        }
        return {maximum};
      });
  amrex::ParallelDescriptor::ReduceRealMax(difference);
  return difference;
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    auto const mesh = ReadTestMesh();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        mesh.geometry.Domain().length(0) == 64 &&
            !mesh.geometry.isPeriodic(0) && mesh.geometry.isPeriodic(1) &&
            mesh.geometry.isPeriodic(2),
        "Sponge response test requires a 64-cell x-open domain.");
    lbm3d::LBM3D reference(0.02, PulseCase(), mesh.geometry, mesh.layout,
                           {0.0, 0.0});
    lbm3d::LBM3D damped(0.02, PulseCase(), mesh.geometry, mesh.layout,
                        {0.15, 0.3});
    reference.InitData();
    damped.InitData();
    for (int step = 0; step < 4; ++step) {
      reference.AdvanceOneStep();
      damped.AdvanceOneStep();
    }
    amrex::Real const difference = MaximumStoredDifference(reference, damped);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::isfinite(difference) && difference > 1.e-8,
        "A nonuniform density pulse must respond to the Type II sponge.");
    amrex::Print() << "SPONGE_RESPONSE max_stored_difference=" << difference
                   << '\n';

    std::array<std::unique_ptr<lbm3d::LBM3D>, 3> waves;
    for (int index = 0; index < 3; ++index) {
      amrex::Real const strength = index == 0 ? 0.0 : (index == 1 ? 0.15 : 0.3);
      waves[index] = std::make_unique<lbm3d::LBM3D>(
          0.02, OutgoingWaveCase(), mesh.geometry, mesh.layout,
          lbm3d::SpongeStrengths{strength, strength});
    }
    for (auto& wave : waves) {
      wave->InitData();
    }
    std::array<amrex::Real, 3> late_probe_max{};
    // The right-going pulse reaches x=40 near step 14. A signal reflected at
    // x=63 returns near step 94 at lattice sound speed 1/sqrt(3).
    for (int step = 1; step <= 110; ++step) {
      for (auto& wave : waves) {
        wave->AdvanceOneStep();
      }
      if (step >= 80) {
        for (int index = 0; index < 3; ++index) {
          late_probe_max[index] = std::max(
              late_probe_max[index], std::abs(ProbeDensity(*waves[index], 40)));
        }
      }
    }
    amrex::Print() << "SPONGE_WAVE probe_x=40 steps=80:110"
                   << " strength0=" << late_probe_max[0]
                   << " strength015=" << late_probe_max[1]
                   << " strength03=" << late_probe_max[2] << '\n';
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::isfinite(late_probe_max[0]) && std::isfinite(late_probe_max[1]) &&
            std::isfinite(late_probe_max[2]) &&
            late_probe_max[0] > late_probe_max[1] &&
            late_probe_max[1] > late_probe_max[2],
        "The outgoing-wave probe must show decreasing late reflection "
        "as the Type II sponge strength grows.");
  }
  amrex::Finalize();
}
