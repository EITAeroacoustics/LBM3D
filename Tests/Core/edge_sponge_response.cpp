#include "TestMesh.H"

#include <CaseData.H>
#include <CaseDefinition.H>
#include <InitialStateWriter.H>
#include <LBM3D.H>
#include <PhysicalPopulations.H>
#include <SpongeData.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

namespace {

constexpr int sponge_width_cells = 16;
constexpr amrex::Real sponge_maximum = 0.3;
constexpr amrex::Real sound_speed = 0.5773502691896257645;
constexpr amrex::Real diagonal_component = 0.7071067811865475244;

lbm3d::SpongeDefinition EdgeDefinition(amrex::Box const& domain) {
  lbm3d::SpongeDefinition definition;
  for (int axis = 1; axis <= 2; ++axis) {
    amrex::Box region = domain;
    region.setSmall(axis, domain.bigEnd(axis) - sponge_width_cells + 1);
    definition.regions.push_back({region, axis, true, sponge_maximum});
  }
  return definition;
}

std::shared_ptr<amrex::MultiFab const> EdgeStrength(TestMesh const& mesh) {
  auto const definition = EdgeDefinition(mesh.geometry.Domain());
  AMREX_ALWAYS_ASSERT(
      lbm3d::SpongeDefinitionValid(definition, mesh.geometry.Domain()));
  auto const layout = lbm3d::BuildSpongeLayout(mesh.layout.boxes, definition);
  amrex::Vector<int> owners;
  owners.reserve(layout.parent_boxes.size());
  for (int parent : layout.parent_boxes) {
    owners.push_back(mesh.layout.mapping[parent]);
  }
  auto field = std::make_shared<amrex::MultiFab>(
      layout.boxes, amrex::DistributionMapping(owners), 1, 0);
  for (amrex::MFIter mfi(*field, false); mfi.isValid(); ++mfi) {
    auto const& box = mfi.validbox();
    std::vector<amrex::Real> host(box.numPts());
    std::size_t offset = 0;
    for (int k = box.smallEnd(2); k <= box.bigEnd(2); ++k) {
      for (int j = box.smallEnd(1); j <= box.bigEnd(1); ++j) {
        for (int i = box.smallEnd(0); i <= box.bigEnd(0); ++i) {
          host[offset++] = lbm3d::SpongeStrengthAt(definition, i, j, k);
        }
      }
    }
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, host.begin(), host.end(),
                     (*field)[mfi].dataPtr());
    amrex::Gpu::streamSynchronize();
  }
  return field;
}

lbm3d::CaseDefinition
PulseCase(std::shared_ptr<amrex::MultiFab const> strength = {}) {
  lbm3d::CaseDefinition definition;
  definition.boundary.lo[1] = lbm3d::BoundaryCondition::FarField;
  definition.boundary.hi[1] = lbm3d::BoundaryCondition::FarField;
  definition.boundary.lo[2] = lbm3d::BoundaryCondition::FarField;
  definition.boundary.hi[2] = lbm3d::BoundaryCondition::FarField;
  definition.sponge_strength = std::move(strength);
  definition.initial_condition = [](lbm3d::InitialStateWriter& writer) {
    writer.Fill([] AMREX_GPU_DEVICE(int, int j, int k) noexcept {
      amrex::Real const y = amrex::Real(j - 32) / 4.0;
      amrex::Real const z = amrex::Real(k - 32) / 4.0;
      amrex::Real const density_change = 1.e-3 * std::exp(-y * y - z * z);
      amrex::Real const diagonal_velocity =
          sound_speed * density_change * diagonal_component;
      return lbm3d::MacroscopicState{1.0 + density_change, 0.0,
                                     diagonal_velocity, diagonal_velocity};
    });
  };
  return definition;
}

amrex::Real ProbeDensity(lbm3d::LBM3D const& solver, int y, int z) {
  auto const& distribution = solver.DistributionState();
  auto const arrays = distribution.const_arrays();
  auto const physical = solver.MakePhysicalPopulationReader();
  amrex::Real density = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Real>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Real> {
        return {j == y && k == z
                    ? physical.ReadMoments(arrays[box], i, j, k).rho - 1.0
                    : 0.0};
      });
  amrex::ParallelDescriptor::ReduceRealSum(density);
  return density / solver.DomainGeometry().Domain().length(0);
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    auto const mesh = ReadTestMesh();
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        mesh.geometry.Domain().length(1) == 64 &&
            mesh.geometry.Domain().length(2) == 64 &&
            mesh.geometry.isPeriodic(0) && !mesh.geometry.isPeriodic(1) &&
            !mesh.geometry.isPeriodic(2),
        "Edge sponge response needs x-periodic, y/z-open 64-cell sides.");
    lbm3d::LBM3D open(0.02, PulseCase(), mesh.geometry, mesh.layout);
    lbm3d::LBM3D sponge(0.02, PulseCase(EdgeStrength(mesh)), mesh.geometry,
                        mesh.layout);
    open.InitData();
    sponge.InitData();
    amrex::Real open_edge = 0.0;
    amrex::Real sponge_edge = 0.0;
    amrex::Real open_late = 0.0;
    amrex::Real sponge_late = 0.0;
    for (int step = 1; step <= 140; ++step) {
      open.AdvanceOneStep();
      sponge.AdvanceOneStep();
      if (step >= 35 && step <= 85) {
        open_edge = std::max(open_edge, std::abs(ProbeDensity(open, 56, 56)));
        sponge_edge =
            std::max(sponge_edge, std::abs(ProbeDensity(sponge, 56, 56)));
      }
      if (step >= 95) {
        open_late = std::max(open_late, std::abs(ProbeDensity(open, 40, 40)));
        sponge_late =
            std::max(sponge_late, std::abs(ProbeDensity(sponge, 40, 40)));
      }
    }
    amrex::Print() << "EDGE_SPONGE_WAVE edge_open=" << open_edge
                   << " edge_sponge=" << sponge_edge
                   << " late_open=" << open_late
                   << " late_sponge=" << sponge_late << '\n';
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::isfinite(open_edge) && std::isfinite(sponge_edge) &&
            open_edge > 5.0 * sponge_edge,
        "The overlapping y/z sponge must attenuate the diagonal pulse "
        "inside the two-face overlap by at least fivefold.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::isfinite(open_late) && std::isfinite(sponge_late) &&
            open_late > 3.0 * sponge_late,
        "The overlapping y/z sponge must reduce the late interior response "
        "by at least threefold.");
  }
  amrex::Finalize();
}
