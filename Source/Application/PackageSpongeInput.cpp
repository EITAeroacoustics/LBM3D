#include "PackageSpongeInput.H"

#include <CasePackage.H>

#include <AMReX.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

namespace lbm3d {

PackageRunInput ReadPackageRunInput(SpongeInputMode sponge_mode) {
  PackageRunInput input{ReadSolverParameters(), {}};
  amrex::ParmParse lbm_pp("lbm3d");
  if (sponge_mode != SpongeInputMode::LegacyWidths) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !lbm_pp.contains("sponge_strength") &&
            !lbm_pp.contains("inlet_sponge_strength") &&
            !lbm_pp.contains("outlet_sponge_strength"),
        sponge_mode == SpongeInputMode::Precomputed
            ? "The case package already stores sponge strengths; remove "
              "runtime lbm3d.sponge_strength inputs."
            : "This case has no sponge widths; remove runtime "
              "lbm3d.sponge_strength inputs or use a sponge case package.");
  } else {
    amrex::Real shared_sponge_strength = input.legacy_sponge_strengths.inlet;
    lbm_pp.query("sponge_strength", shared_sponge_strength);
    input.legacy_sponge_strengths = {shared_sponge_strength,
                                     shared_sponge_strength};
    lbm_pp.query("inlet_sponge_strength", input.legacy_sponge_strengths.inlet);
    lbm_pp.query("outlet_sponge_strength",
                 input.legacy_sponge_strengths.outlet);
  }
  return input;
}

SpongeInputMode PackageSpongeInputMode(LoadedCasePackage const& package) {
  if (!package.sponge_layout.boxes.empty()) {
    return SpongeInputMode::Precomputed;
  }
  if (package.boundary.inlet_sponge_width_cells > 0 ||
      package.boundary.outlet_sponge_width_cells > 0) {
    return SpongeInputMode::LegacyWidths;
  }
  return SpongeInputMode::None;
}

void PrintSpongeRunConfiguration(LoadedCasePackage const& package,
                                 SpongeStrengths const& legacy_strengths,
                                 SpongeInputMode sponge_mode) {
  if (sponge_mode == SpongeInputMode::Precomputed) {
    amrex::Print() << " sponge_mode=precomputed sparse_cells="
                   << package.sponge_layout.boxes.numPts()
                   << " sponge_overlap=rss_local_max_cap";
  } else if (sponge_mode == SpongeInputMode::LegacyWidths) {
    amrex::Print() << " sponge_mode=legacy_widths inlet_sponge_width_cells="
                   << package.boundary.inlet_sponge_width_cells
                   << " outlet_sponge_width_cells="
                   << package.boundary.outlet_sponge_width_cells
                   << " inlet_sponge_strength=" << legacy_strengths.inlet
                   << " outlet_sponge_strength=" << legacy_strengths.outlet;
  } else {
    amrex::Print() << " sponge_mode=none";
  }
}

} // namespace lbm3d
