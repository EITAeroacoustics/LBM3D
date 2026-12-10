#include "PackageInitialState.H"
#include "LegacySpongeField.H"
#include "PackageSpongeMode.H"

#include <CasePackage.H>
#include <GridLayout.H>
#include <InitialStateWriter.H>
#include <SpongePackage.H>

#include <AMReX_Arena.H>
#include <AMReX_MultiFab.H>

namespace lbm3d {

CaseDefinition MakePackageCaseDefinition(
    LoadedCasePackage const& package, std::string const& directory, int level,
    GridLayout const& layout, LegacySpongeStrengths const& legacy_strengths) {
  CaseDefinition definition;
  definition.boundary = package.boundary;
  if (level == 0) {
    SpongeInputMode const sponge_mode = PackageSpongeInputMode(package);
    if (sponge_mode == SpongeInputMode::Precomputed) {
      definition.sponge_strength =
          ReadSpongeStrength(directory, package.sponge_layout, layout.mapping);
    } else if (sponge_mode == SpongeInputMode::LegacyWidths) {
      definition.sponge_strength =
          MakeLegacySpongeField(layout, LevelGeometry(package, 0),
                                package.boundary, legacy_strengths);
    }
    if (definition.sponge_strength) {
      definition.sponge_reference = SpongeReferenceState{
          package.boundary.outlet_density, package.boundary.inlet_velocity};
    }
  }
  // Widths belong to the package adapter; solver levels use coefficients.
  definition.boundary.inlet_sponge_width_cells = 0;
  definition.boundary.outlet_sponge_width_cells = 0;
  definition.uniform_body_force = package.uniform_body_force;
  definition.initial_condition = [directory, level, boxes = layout.boxes,
                                  mapping = layout.mapping](
                                     InitialStateWriter& writer) {
    amrex::MultiFab macros(boxes, mapping, 4, 0,
                           amrex::MFInfo().SetArena(amrex::The_Cpu_Arena()));
    ReadLevelInitialMacros(directory, level, macros);
    writer.FillFromMacroField(macros);
  };
  return definition;
}

} // namespace lbm3d
