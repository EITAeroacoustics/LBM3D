#include "LegacySpongeField.H"
#include "LegacySpongeProfile.H"

#include <GridLayout.H>
#include <PhysicalConditions.H>
#include <SpongeData.H>

#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_GpuLaunch.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>

#include <cmath>
#include <cstdint>

namespace lbm3d {

std::shared_ptr<amrex::MultiFab const>
MakeLegacySpongeField(GridLayout const& layout, amrex::Geometry const& geometry,
                      BoundaryConditions const& boundary,
                      LegacySpongeStrengths const& strengths) {
  amrex::Box const domain = geometry.Domain();
  int const inlet_width = boundary.inlet_sponge_width_cells;
  int const outlet_width = boundary.outlet_sponge_width_cells;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      inlet_width >= 0 && outlet_width >= 0 &&
          std::int64_t{inlet_width} + outlet_width < domain.length(0) &&
          std::isfinite(strengths.inlet) && strengths.inlet >= 0.0 &&
          std::isfinite(strengths.outlet) && strengths.outlet >= 0.0,
      "Legacy sponge widths must fit the x domain and strengths must be "
      "finite and nonnegative.");

  LegacySpongeProfile profile;
  profile.lo_x = domain.smallEnd(0);
  profile.hi_x = domain.bigEnd(0);
  profile.inlet_width = inlet_width;
  profile.outlet_width = outlet_width;
  profile.inlet_strength = strengths.inlet;
  profile.outlet_strength = strengths.outlet;
  SpongeDefinition definition;
  if (inlet_width > 0 && strengths.inlet > 0.0) {
    amrex::Box region = domain;
    region.setBig(0, domain.smallEnd(0) + inlet_width - 1);
    definition.regions.push_back({region, 0, false, strengths.inlet});
  }
  if (outlet_width > 0 && strengths.outlet > 0.0) {
    amrex::Box region = domain;
    region.setSmall(0, domain.bigEnd(0) - outlet_width + 1);
    definition.regions.push_back({region, 0, true, strengths.outlet});
  }
  if (definition.regions.empty()) {
    return {};
  }
  SpongeLayout const sponge_layout =
      BuildSpongeLayout(layout.boxes, definition);
  amrex::Vector<int> owners;
  owners.reserve(sponge_layout.parent_boxes.size());
  for (int parent : sponge_layout.parent_boxes) {
    owners.push_back(layout.mapping[parent]);
  }
  auto field = std::make_shared<amrex::MultiFab>(
      sponge_layout.boxes, amrex::DistributionMapping(owners), 1, 0);
  for (amrex::MFIter mfi(*field, false); mfi.isValid(); ++mfi) {
    auto const values = (*field)[mfi].array();
    amrex::ParallelFor(mfi.validbox(),
                       [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
                         values(i, j, k, 0) = profile.Strength(i);
                       });
  }
  amrex::Gpu::streamSynchronize();
  return field;
}

} // namespace lbm3d
