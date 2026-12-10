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
#include <AMReX_ParmParse.H>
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
constexpr amrex::Real corner_diagonal_component = 0.5773502691896257645;

lbm3d::SpongeDefinition AbsorptionDefinition(amrex::Box const& domain,
                                             int active_faces) {
  lbm3d::SpongeDefinition definition;
  for (int axis = active_faces == 2 ? 1 : 0; axis <= 2; ++axis) {
    if (active_faces == 6) {
      amrex::Box lower = domain;
      lower.setBig(axis, domain.smallEnd(axis) + sponge_width_cells - 1);
      definition.regions.push_back({lower, axis, false, sponge_maximum});
    }
    amrex::Box region = domain;
    region.setSmall(axis, domain.bigEnd(axis) - sponge_width_cells + 1);
    definition.regions.push_back({region, axis, true, sponge_maximum});
  }
  return definition;
}

std::shared_ptr<amrex::MultiFab const> AbsorptionStrength(TestMesh const& mesh,
                                                          int active_faces) {
  auto const definition =
      AbsorptionDefinition(mesh.geometry.Domain(), active_faces);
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
PulseCase(bool three_dimensional,
          std::shared_ptr<amrex::MultiFab const> strength = {}) {
  lbm3d::CaseDefinition definition;
  if (three_dimensional) {
    definition.boundary.lo[0] = lbm3d::BoundaryCondition::VelocityInlet;
    definition.boundary.hi[0] = lbm3d::BoundaryCondition::PressureOutlet;
  }
  definition.boundary.lo[1] = lbm3d::BoundaryCondition::FarField;
  definition.boundary.hi[1] = lbm3d::BoundaryCondition::FarField;
  definition.boundary.lo[2] = lbm3d::BoundaryCondition::FarField;
  definition.boundary.hi[2] = lbm3d::BoundaryCondition::FarField;
  definition.sponge_strength = std::move(strength);
  if (definition.sponge_strength) {
    definition.sponge_reference =
        lbm3d::SpongeReferenceState{1.0, {0.0, 0.0, 0.0}};
  }
  definition.initial_condition = [three_dimensional](
                                     lbm3d::InitialStateWriter& writer) {
    writer.Fill([=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      amrex::Real const x = three_dimensional ? amrex::Real(i - 32) / 4.0 : 0.0;
      amrex::Real const y = amrex::Real(j - 32) / 4.0;
      amrex::Real const z = amrex::Real(k - 32) / 4.0;
      amrex::Real const density_change =
          1.e-3 * std::exp(-x * x - y * y - z * z);
      amrex::Real const diagonal_velocity =
          sound_speed * density_change *
          (three_dimensional ? corner_diagonal_component : diagonal_component);
      return lbm3d::MacroscopicState{
          1.0 + density_change, three_dimensional ? diagonal_velocity : 0.0,
          diagonal_velocity, diagonal_velocity};
    });
  };
  return definition;
}

amrex::Real ProbeDensity(lbm3d::LBM3D const& solver, int position,
                         bool three_dimensional) {
  auto const& distribution = solver.DistributionState();
  auto const arrays = distribution.const_arrays();
  auto const physical = solver.MakePhysicalPopulationReader();
  amrex::Real density = amrex::ParReduce(
      amrex::TypeList<amrex::ReduceOpSum>{}, amrex::TypeList<amrex::Real>{},
      distribution, amrex::IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> amrex::GpuTuple<amrex::Real> {
        return {(!three_dimensional || i == position) && j == position &&
                        k == position
                    ? physical.ReadMoments(arrays[box], box, i, j, k).rho - 1.0
                    : 0.0};
      });
  amrex::ParallelDescriptor::ReduceRealSum(density);
  // Average along the periodic edge; sample one cell at the 3D corner.
  return three_dimensional
             ? density
             : density / solver.DomainGeometry().Domain().length(0);
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    auto const mesh = ReadTestMesh();
    int active_faces = 2;
    amrex::ParmParse("test").query("sponge_faces", active_faces);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        active_faces == 2 || active_faces == 3 || active_faces == 6,
        "Sponge response fixture supports 2, 3 or 6 active faces.");
    bool const three_dimensional = active_faces != 2;
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        mesh.geometry.Domain().length(1) == 64 &&
            mesh.geometry.Domain().length(2) == 64 &&
            mesh.geometry.Domain().length(0) == (three_dimensional ? 64 : 8) &&
            mesh.geometry.isPeriodic(0) == !three_dimensional &&
            !mesh.geometry.isPeriodic(1) && !mesh.geometry.isPeriodic(2),
        "Sponge response needs a 64-cell open y/z domain and the selected "
        "x-periodic edge or x-open corner geometry.");
    lbm3d::LBM3D open(0.02, PulseCase(three_dimensional), mesh.geometry,
                      mesh.layout);
    lbm3d::LBM3D sponge(
        0.02,
        PulseCase(three_dimensional, AbsorptionStrength(mesh, active_faces)),
        mesh.geometry, mesh.layout);
    open.InitData();
    sponge.InitData();
    amrex::Real open_overlap = 0.0;
    amrex::Real sponge_overlap = 0.0;
    amrex::Real open_opposite = 0.0;
    amrex::Real sponge_opposite = 0.0;
    amrex::Real open_late = 0.0;
    amrex::Real sponge_late = 0.0;
    for (int step = 1; step <= 140; ++step) {
      open.AdvanceOneStep();
      sponge.AdvanceOneStep();
      if (step >= 35 && step <= 85) {
        open_overlap = std::max(
            open_overlap, std::abs(ProbeDensity(open, 56, three_dimensional)));
        sponge_overlap =
            std::max(sponge_overlap,
                     std::abs(ProbeDensity(sponge, 56, three_dimensional)));
        if (active_faces == 6) {
          open_opposite =
              std::max(open_opposite, std::abs(ProbeDensity(open, 8, true)));
          sponge_opposite = std::max(sponge_opposite,
                                     std::abs(ProbeDensity(sponge, 8, true)));
        }
      }
      if (step >= 95) {
        open_late = std::max(
            open_late, std::abs(ProbeDensity(open, 40, three_dimensional)));
        sponge_late = std::max(
            sponge_late, std::abs(ProbeDensity(sponge, 40, three_dimensional)));
      }
    }
    amrex::Print() << "MULTIFACE_SPONGE_WAVE faces=" << active_faces
                   << " overlap_open=" << open_overlap
                   << " overlap_sponge=" << sponge_overlap
                   << " late_open=" << open_late
                   << " late_sponge=" << sponge_late << '\n';
    if (active_faces == 6) {
      amrex::Print() << "SIX_FACE_MIN_OVERLAP open=" << open_opposite
                     << " sponge=" << sponge_opposite << '\n';
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          std::isfinite(open_opposite) && std::isfinite(sponge_opposite) &&
              open_opposite > 5.0 * sponge_opposite,
          "The three min-face sponges must attenuate the early pulse in "
          "their overlap by at least fivefold.");
    }
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::isfinite(open_overlap) && std::isfinite(sponge_overlap) &&
            open_overlap > 5.0 * sponge_overlap,
        "Overlapping face sponges must attenuate the local Gaussian pulse "
        "by at least fivefold.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        std::isfinite(open_late) && std::isfinite(sponge_late) &&
            open_late > 3.0 * sponge_late,
        "Overlapping face sponges must reduce the late interior response "
        "by at least threefold.");
  }
  amrex::Finalize();
}
