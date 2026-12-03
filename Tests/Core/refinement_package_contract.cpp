#include <CasePackage.H>

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <array>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <string>

namespace {

void CheckField(amrex::MultiFab const& field,
                std::array<amrex::Real, 4> const& expected,
                amrex::Long expected_cells) {
  amrex::Long local_cells = 0;
  amrex::Long local_errors = 0;
  for (amrex::MFIter mfi(field, false); mfi.isValid(); ++mfi) {
    auto const values = field.const_array(mfi);
    for (amrex::BoxIterator cell(mfi.validbox()); cell.ok(); ++cell) {
      amrex::IntVect const& index = cell();
      ++local_cells;
      for (int component = 0; component < 4; ++component) {
        local_errors += values(index, component) != expected[component];
      }
    }
  }
  amrex::ParallelDescriptor::ReduceLongSum(local_cells);
  amrex::ParallelDescriptor::ReduceLongSum(local_errors);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      local_cells == expected_cells && local_errors == 0,
      "Refined package distributed field mismatch.");
}

void CheckFiniteField(amrex::MultiFab const& field,
                      amrex::Long expected_cells) {
  amrex::Long local_cells = 0;
  amrex::Long local_errors = 0;
  for (amrex::MFIter mfi(field, false); mfi.isValid(); ++mfi) {
    auto const values = field.const_array(mfi);
    for (amrex::BoxIterator cell(mfi.validbox()); cell.ok(); ++cell) {
      amrex::IntVect const& index = cell();
      ++local_cells;
      local_errors +=
          !(std::isfinite(values(index, 0)) && values(index, 0) > 0.0);
      for (int component = 1; component < 4; ++component) {
        local_errors += !std::isfinite(values(index, component));
      }
    }
  }
  amrex::ParallelDescriptor::ReduceLongSum(local_cells);
  amrex::ParallelDescriptor::ReduceLongSum(local_errors);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      local_cells == expected_cells && local_errors == 0,
      "Refined package contains invalid distributed macro fields.");
}

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    std::string directory;
    amrex::ParmParse("package").get("path", directory);
    auto const package = lbm3d::ReadCasePackage(directory);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(!package.refined_levels.empty(),
                                     "Expected a 2:1 refined package.");
    std::array<amrex::Real, 4> const expected{1.125, 0.0125, -0.025, 0.05};
    std::ostringstream cell_counts;
    for (int level = 0; level < lbm3d::LevelCount(package); ++level) {
      auto const& boxes = lbm3d::LevelBoxes(package, level);
      amrex::MultiFab field(boxes, lbm3d::SelectLevelMapping(package, level), 4,
                            0,
                            amrex::MFInfo().SetArena(amrex::The_Cpu_Arena()));
      lbm3d::ReadLevelInitialMacros(directory, level, field);
      if (package.has_surfels) {
        CheckFiniteField(field, boxes.numPts());
      } else {
        CheckField(field, expected, boxes.numPts());
      }
      cell_counts << " level" << level << "_cells=" << boxes.numPts();
    }
    amrex::Long surfel_directions = 0;
    amrex::Long surfel_fluid_cells = 0;
    if (package.has_surfels) {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          package.version == "LBM3D_CASE_V11" &&
              package.surfel_level == lbm3d::LevelCount(package) - 1,
          "Refined Surfel package must place geometry on the finest level.");
      int const finest = package.surfel_level;
      auto const mapping = lbm3d::SelectLevelMapping(package, finest);
      auto local_surfels =
          lbm3d::ReadRefinedSurfelBoxes(directory, package, mapping);
      amrex::Long local_boxes = local_surfels.size();
      for (auto const& box : local_surfels) {
        surfel_directions += box.directions.size();
        surfel_fluid_cells += box.fluid_cells.size();
      }
      amrex::ParallelDescriptor::ReduceLongSum(local_boxes);
      amrex::ParallelDescriptor::ReduceLongSum(surfel_directions);
      amrex::ParallelDescriptor::ReduceLongSum(surfel_fluid_cells);
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          local_boxes == lbm3d::LevelBoxes(package, finest).size() &&
              surfel_directions > 0 && surfel_fluid_cells > 0,
          "V11 distributed Surfel records must cover every finest box and "
          "contain the static surface.");
    }
    amrex::Print() << "REFINEMENT_PACKAGE_PASS ranks="
                   << amrex::ParallelDescriptor::NProcs()
                   << " levels=" << lbm3d::LevelCount(package)
                   << cell_counts.str()
                   << " surfel_level=" << package.surfel_level
                   << " surfel_directions=" << surfel_directions
                   << " surfel_fluid_cells=" << surfel_fluid_cells << '\n';
  }
  amrex::Finalize();
  return EXIT_SUCCESS;
}
