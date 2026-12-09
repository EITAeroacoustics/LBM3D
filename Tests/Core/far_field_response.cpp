#include "TestMesh.H"

#include <CaseData.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <PhysicalPopulations.H>

#include <AMReX.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_MultiFab.H>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <utility>

namespace {

lbm3d::CaseDefinition PulseCase(bool far_field) {
  lbm3d::CaseDefinition definition;
  for (int side = 0; side < 2; ++side) {
    auto& condition =
        side == 0 ? definition.boundary.lo[1] : definition.boundary.hi[1];
    condition = far_field ? lbm3d::BoundaryCondition::FarField
                          : lbm3d::BoundaryCondition::NoSlipWall;
  }
  definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
    writer.Fill([] AMREX_GPU_DEVICE(int, int j, int) noexcept {
      amrex::Real const distance = amrex::Real(j - 32) / 4.0;
      amrex::Real const density_change = 1.e-3 * std::exp(-distance * distance);
      constexpr amrex::Real sound_speed = 0.5773502691896257645;
      return lbm3d::MacroscopicState{1.0 + density_change, 0.0,
                                     sound_speed * density_change, 0.0};
    });
  };
  return definition;
}

lbm3d::CaseDefinition
MatchedSpongeCase(std::shared_ptr<amrex::MultiFab> strength) {
  lbm3d::CaseDefinition definition;
  definition.boundary.lo[1] = lbm3d::BoundaryCondition::FarField;
  definition.boundary.hi[1] = lbm3d::BoundaryCondition::FarField;
  definition.boundary.outlet_density = 1.05;
  definition.boundary.inlet_velocity = {0.02, 0.0, 0.0};
  definition.sponge_strength = std::move(strength);
  definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
    writer.Fill([] AMREX_GPU_DEVICE(int, int, int) noexcept {
      return lbm3d::MacroscopicState{1.05, 0.02, 0.0, 0.0};
    });
  };
  return definition;
}

amrex::Real Probe(lbm3d::LBM3D const& solver, int y) {
  auto const& distribution = solver.DistributionState();
  auto const arrays = distribution.const_arrays();
  auto const physical = solver.MakePhysicalPopulationReader();
  amrex::Real density_change = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Real>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Real> {
        return {j == y ? physical.ReadMoments(arrays[box], i, j, k).rho - 1.0
                       : 0.0};
      });
  amrex::ParallelDescriptor::ReduceRealSum(density_change);
  auto const domain = solver.DomainGeometry().Domain();
  return density_change / amrex::Real(domain.length(0) * domain.length(2));
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    auto const mesh = ReadTestMesh();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        mesh.geometry.Domain().length(1) == 64 && mesh.geometry.isPeriodic(0) &&
            !mesh.geometry.isPeriodic(1) && mesh.geometry.isPeriodic(2),
        "Far-field response test requires a 64-cell y-open domain.");
    int invalid_sponge = 0;
    amrex::ParmParse("test").query("invalid_sponge", invalid_sponge);
    if (invalid_sponge != 0) {
      auto strength = std::make_shared<amrex::MultiFab>(
          mesh.layout.boxes, mesh.layout.mapping, 1, 0);
      strength->setVal(-0.1);
      lbm3d::LBM3D rejected(0.02, MatchedSpongeCase(std::move(strength)),
                            mesh.geometry, mesh.layout);
      rejected.InitData();
      throw std::runtime_error("Negative sponge strength was accepted.");
    }
    lbm3d::LBM3D open(0.02, PulseCase(true), mesh.geometry, mesh.layout);
    lbm3d::LBM3D wall(0.02, PulseCase(false), mesh.geometry, mesh.layout);
    open.InitData();
    wall.InitData();
    amrex::Real open_late = 0.0;
    amrex::Real wall_late = 0.0;
    for (int step = 1; step <= 110; ++step) {
      open.AdvanceOneStep();
      wall.AdvanceOneStep();
      if (step >= 80) {
        open_late = std::max(open_late, std::abs(Probe(open, 40)));
        wall_late = std::max(wall_late, std::abs(Probe(wall, 40)));
      }
    }
    amrex::Print() << "FAR_FIELD_WAVE probe_y=40 steps=80:110"
                   << " open=" << open_late << " wall=" << wall_late << '\n';
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::isfinite(open_late) && std::isfinite(wall_late) &&
            wall_late > 0.0 && open_late < wall_late,
        "The y far-field pulse must reflect less than a no-slip wall.");

    // A supplied y-face sponge must use the case reference state even when x
    // is periodic. An implicit x-open dependency would pull rho toward 1.
    auto strength = std::make_shared<amrex::MultiFab>(
        mesh.layout.boxes, mesh.layout.mapping, 1, 0);
    strength->setVal(0.2);
    lbm3d::LBM3D matched(0.02, MatchedSpongeCase(std::move(strength)),
                         mesh.geometry, mesh.layout);
    matched.InitData();
    amrex::Real const initial_density = Probe(matched, 32);
    matched.AdvanceOneStep();
    amrex::Real const advanced_density = Probe(matched, 32);
    amrex::Print() << "SPONGE_REFERENCE initial_density=" << initial_density
                   << " advanced_density=" << advanced_density << '\n';
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::abs(advanced_density - initial_density) < 1.e-4,
        "A y-face sponge must preserve a uniform state that matches its "
        "configured far-field reference.");
  }
  amrex::Finalize();
}
