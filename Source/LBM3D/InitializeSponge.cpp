#include "LBM3D.H"
#include "LegacySpongeProfile.H"

#include <SpongeData.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_Math.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>

#include <memory>

using namespace amrex;

namespace lbm3d {

namespace {

std::shared_ptr<MultiFab> BuildLegacySpongeStrength(
    DistributionFab const& distribution, Geometry const& geometry,
    BoundaryConditions const& boundary, SpongeStrengths const& strengths) {
  Box const domain = geometry.Domain();
  LegacySpongeProfile profile;
  profile.lo_x = domain.smallEnd(0);
  profile.hi_x = domain.bigEnd(0);
  profile.inlet_width = boundary.inlet_sponge_width_cells;
  profile.outlet_width = boundary.outlet_sponge_width_cells;
  profile.inlet_strength = strengths.inlet;
  profile.outlet_strength = strengths.outlet;
  SpongeDefinition definition;
  if (profile.inlet_width > 0 && profile.inlet_strength > 0.0) {
    Box region = domain;
    region.setBig(0, domain.smallEnd(0) + profile.inlet_width - 1);
    definition.regions.push_back({region, 0, false, profile.inlet_strength});
  }
  if (profile.outlet_width > 0 && profile.outlet_strength > 0.0) {
    Box region = domain;
    region.setSmall(0, domain.bigEnd(0) - profile.outlet_width + 1);
    definition.regions.push_back({region, 0, true, profile.outlet_strength});
  }
  if (definition.regions.empty()) {
    return {};
  }
  SpongeLayout const layout =
      BuildSpongeLayout(distribution.boxArray(), definition);
  amrex::Vector<int> owners;
  owners.reserve(layout.parent_boxes.size());
  for (int parent : layout.parent_boxes) {
    owners.push_back(distribution.DistributionMap()[parent]);
  }
  auto field = std::make_shared<MultiFab>(layout.boxes,
                                          DistributionMapping(owners), 1, 0);
  for (MFIter mfi(*field, false); mfi.isValid(); ++mfi) {
    auto const values = (*field)[mfi].array();
    ParallelFor(mfi.validbox(),
                [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                  values(i, j, k, 0) = profile.Strength(i);
                });
  }
  Gpu::streamSynchronize();
  return field;
}

void ValidateSpongeStrength(MultiFab const& strength) {
  auto const values = strength.const_arrays();
  Long invalid_cells = ParReduce(
      TypeList<ReduceOpSum>{}, TypeList<Long>{}, strength, IntVect(0),
      [=] AMREX_GPU_DEVICE(int box, int i, int j,
                           int k) noexcept -> GpuTuple<Long> {
        Real const value = values[box](i, j, k, 0);
        return {Math::isfinite(value) && value >= 0.0 ? Long(0) : Long(1)};
      });
  ParallelDescriptor::ReduceLongSum(invalid_cells);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      invalid_cells == 0,
      "Sponge strength field contains nonfinite or negative coefficients; "
      "regenerate the case package or correct CaseDefinition.sponge_strength.");
}

} // namespace

void LBM3D::InitializeSponge() {
  if (!m_sponge_strength) {
    m_sponge_strength = BuildLegacySpongeStrength(
        m_distribution, m_geometry, m_boundary, m_legacy_sponge_strengths);
  }
  if (m_sponge_strength) {
    ValidateSpongeStrength(*m_sponge_strength);
  }
}

} // namespace lbm3d
