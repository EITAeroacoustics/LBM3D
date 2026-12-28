#include "PackageInitialState.H"

#include <CasePackage.H>
#include <GridLayout.H>
#include <SurfelData.H>
#include <InitialStateWriter.H>

#include <AMReX_Arena.H>
#include <AMReX_MultiFab.H>

namespace lbm3d {

CaseDefinition MakePackageCaseDefinition(
    LoadedCasePackage const& package, std::string const& directory, int level,
    GridLayout const& layout, std::vector<SurfelBoxData> const* rest) {
  auto const& files = package.FilesFor(directory);
  CaseDefinition definition;
  definition.boundary = package.boundary;
  if (level == 0) {
    if (!package.sponge_layout.boxes.empty()) {
      definition.sponge_strength =
          files.ReadSpongeStrength(package.sponge_layout, layout.mapping);
    }
    if (definition.sponge_strength) {
      definition.sponge_reference =
          SpongeReferenceState{package.boundary.reference_density,
                               package.boundary.reference_velocity};
    }
  }
  definition.uniform_body_force = package.uniform_body_force;
  definition.initial_condition = [files, level, boxes = layout.boxes,
                                  mapping = layout.mapping,
                                  rest](InitialStateWriter& writer) {
    amrex::MultiFab macros(boxes, mapping, 4, 0,
                           amrex::MFInfo().SetArena(amrex::The_Cpu_Arena()));
    files.ReadLevelInitialMacros(level, macros);
    // Only fresh stationary EB2 starts use this borrowed level. A checkpoint
    // replaces the initializer before it runs. Never modify positive cuts.
    if (rest)
      for (auto const& box : *rest) {
        auto const field = macros[box.box_id].array();
        for (auto const& cell : box.fluid_cells)
          if (cell.volume == 0.) {
            auto const& c = cell.cell;
            field(c[0], c[1], c[2], 0) = 1.;
            for (int d = 1; d <= 3; ++d)
              field(c[0], c[1], c[2], d) = 0.;
          }
      }
    writer.FillFromMacroField(macros);
  };
  return definition;
}

} // namespace lbm3d
