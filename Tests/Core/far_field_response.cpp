#include "TestMesh.H"

#include <CaseData.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <PhysicalPopulations.H>
#include <SpongeData.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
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

constexpr int y_sponge_width_cells = 8;
constexpr amrex::Real minimum_sponge_reduction = 10.0;

lbm3d::CaseDefinition
PulseCase(bool far_field, std::shared_ptr<amrex::MultiFab const> sponge = {}) {
  lbm3d::CaseDefinition definition;
  definition.sponge_strength = std::move(sponge);
  if (definition.sponge_strength) {
    definition.sponge_reference =
        lbm3d::SpongeReferenceState{1.0, {0.0, 0.0, 0.0}};
  }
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
MatchedSpongeCase(std::shared_ptr<amrex::MultiFab> strength,
                  amrex::Real reference_density = 1.05) {
  lbm3d::CaseDefinition definition;
  definition.boundary.lo[1] = lbm3d::BoundaryCondition::FarField;
  definition.boundary.hi[1] = lbm3d::BoundaryCondition::FarField;
  definition.boundary.reference_density = reference_density;
  definition.boundary.reference_velocity = {0.02, 0.0, 0.0};
  definition.sponge_strength = std::move(strength);
  definition.sponge_reference =
      lbm3d::SpongeReferenceState{reference_density, {0.02, 0.0, 0.0}};
  definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
    writer.Fill([] AMREX_GPU_DEVICE(int, int, int) noexcept {
      return lbm3d::MacroscopicState{1.05, 0.02, 0.0, 0.0};
    });
  };
  return definition;
}

std::shared_ptr<amrex::MultiFab>
AllocateSpongeField(TestMesh const& mesh, lbm3d::SpongeRegion const& region) {
  lbm3d::SpongeDefinition definition;
  definition.regions.push_back(region);
  auto const layout = lbm3d::BuildSpongeLayout(mesh.layout.boxes, definition);
  return std::make_shared<amrex::MultiFab>(
      layout.boxes, layout.Mapping(mesh.layout.mapping), 1, 0);
}

std::shared_ptr<amrex::MultiFab> YFaceStrength(TestMesh const& mesh,
                                               amrex::Real value) {
  amrex::Box const domain = mesh.geometry.Domain();
  amrex::Box region = domain;
  region.setBig(1, domain.smallEnd(1) + y_sponge_width_cells - 1);
  auto strength = AllocateSpongeField(mesh, {region, 1, false, 0.2});
  strength->setVal(value);
  return strength;
}

std::shared_ptr<amrex::MultiFab> YUpperSpongeProfile(TestMesh const& mesh,
                                                     amrex::Real maximum) {
  amrex::Box const domain = mesh.geometry.Domain();
  amrex::Box region = domain;
  region.setSmall(1, domain.bigEnd(1) - y_sponge_width_cells + 1);
  auto strength = AllocateSpongeField(mesh, {region, 1, true, maximum});
  int const upper_y = domain.bigEnd(1);
  for (amrex::MFIter mfi(*strength, false); mfi.isValid(); ++mfi) {
    auto const values = (*strength)[mfi].array();
    amrex::ParallelFor(mfi.validbox(),
                       [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                         amrex::Real const position =
                             amrex::Real(y_sponge_width_cells - (upper_y - j)) /
                             y_sponge_width_cells;
                         values(i, j, k, 0) = maximum * position * position;
                       });
  }
  amrex::Gpu::streamSynchronize();
  return strength;
}

amrex::Real ProbeDensityChange(lbm3d::LBM3D const& solver, int y) {
  auto const& distribution = solver.DistributionState();
  auto const arrays = distribution.const_arrays();
  auto const physical = solver.MakePhysicalPopulationReader();
  amrex::Real density_change = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Real>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Real> {
        return {j == y
                    ? physical.ReadMoments(arrays[box], box, i, j, k).rho - 1.0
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
    amrex::ParmParse test("test");
    test.query("invalid_sponge", invalid_sponge);
    lbm3d::PhysicsParameters physics;
    test.query("smagorinsky_cs", physics.relaxation.cs);
    if (invalid_sponge != 0) {
      lbm3d::LBM3D rejected(0.02, physics,
                            MatchedSpongeCase(YFaceStrength(mesh, -0.1)),
                            mesh.geometry, mesh.layout);
      rejected.InitData();
      throw std::runtime_error("Negative sponge strength was accepted.");
    }
    lbm3d::LBM3D open(0.02, physics, PulseCase(true), mesh.geometry,
                      mesh.layout);
    lbm3d::LBM3D wall(0.02, physics, PulseCase(false), mesh.geometry,
                      mesh.layout);
    lbm3d::LBM3D sponge(0.02, physics,
                        PulseCase(true, YUpperSpongeProfile(mesh, 0.2)),
                        mesh.geometry, mesh.layout);
    open.InitData();
    wall.InitData();
    sponge.InitData();
    amrex::Real open_late = 0.0;
    amrex::Real wall_late = 0.0;
    amrex::Real sponge_late = 0.0;
    for (int step = 1; step <= 110; ++step) {
      open.AdvanceOneStep();
      wall.AdvanceOneStep();
      sponge.AdvanceOneStep();
      if (step >= 80) {
        open_late = std::max(open_late, std::abs(ProbeDensityChange(open, 40)));
        wall_late = std::max(wall_late, std::abs(ProbeDensityChange(wall, 40)));
        sponge_late =
            std::max(sponge_late, std::abs(ProbeDensityChange(sponge, 40)));
      }
    }
    amrex::Print() << "FAR_FIELD_WAVE probe_y=40 steps=80:110"
                   << " open=" << open_late << " wall=" << wall_late << '\n';
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::isfinite(open_late) && std::isfinite(wall_late) &&
            wall_late > 0.0 && open_late < wall_late,
        "The y far-field pulse must reflect less than a no-slip wall.");
    amrex::Print() << "Y_SPONGE_WAVE probe_y=40 width=" << y_sponge_width_cells
                   << " maximum=0.2 steps=80:110"
                   << " open=" << open_late << " sponge=" << sponge_late
                   << '\n';
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::isfinite(sponge_late) &&
            open_late > minimum_sponge_reduction * sponge_late,
        "A y-face Type II sponge must reduce the returned pulse by at least "
        "tenfold relative to the same far-field boundary without a sponge.");

    // A supplied y-face sponge must use the case reference state even when x
    // is periodic. An implicit x-open dependency would pull rho toward 1.
    lbm3d::LBM3D matched(0.02, physics,
                         MatchedSpongeCase(YFaceStrength(mesh, 0.2)),
                         mesh.geometry, mesh.layout);
    lbm3d::LBM3D shifted(0.02, physics,
                         MatchedSpongeCase(YFaceStrength(mesh, 0.2), 1.0),
                         mesh.geometry, mesh.layout);
    matched.InitData();
    shifted.InitData();
    amrex::Real const initial_density_change = ProbeDensityChange(matched, 2);
    matched.AdvanceOneStep();
    shifted.AdvanceOneStep();
    amrex::Real const advanced_density_change = ProbeDensityChange(matched, 2);
    amrex::Real const shifted_density_change = ProbeDensityChange(shifted, 2);
    amrex::Print() << "SPONGE_REFERENCE probe_y=2 initial_density_change="
                   << initial_density_change
                   << " advanced_density_change=" << advanced_density_change
                   << " shifted_density_change=" << shifted_density_change
                   << '\n';
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::abs(advanced_density_change - initial_density_change) < 1.e-4 &&
            advanced_density_change - shifted_density_change > 5.e-3,
        "A y-face sponge must preserve a uniform state that matches its "
        "configured far-field reference and respond to a changed reference.");
  }
  amrex::Finalize();
}
