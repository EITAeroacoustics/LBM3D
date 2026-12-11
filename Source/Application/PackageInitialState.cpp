#include "PackageInitialState.H"

#include <CasePackage.H>
#include <GridLayout.H>
#include <InitialStateWriter.H>
#include <SpongePackage.H>

#include <AMReX_Arena.H>
#include <AMReX_MultiFab.H>

namespace lbm3d {

CaseDefinition MakePackageCaseDefinition(LoadedCasePackage const& package,
                                         std::string const& directory,
                                         int level, GridLayout const& layout) {
  CaseDefinition definition;
  definition.boundary = package.boundary;
  if (level == 0) {
    if (!package.sponge_layout.boxes.empty()) {
      definition.sponge_strength =
          ReadSpongeStrength(directory, package.sponge_layout, layout.mapping);
    }
    if (definition.sponge_strength) {
      definition.sponge_reference =
          SpongeReferenceState{package.boundary.reference_density,
                               package.boundary.reference_velocity};
    }
  }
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
