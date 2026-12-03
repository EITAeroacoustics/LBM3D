#include <CasePackage.H>

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <array>
#include <cstdlib>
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

} // namespace

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    std::string directory;
    amrex::ParmParse("package").get("path", directory);
    auto const package = lbm3d::ReadCasePackage(directory);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(package.fine_level.has_value() &&
                                         package.fine_level->ratio == 2,
                                     "Expected a fixed 2:1 refined package.");
    amrex::MultiFab coarse(package.boxes, lbm3d::SelectCaseMapping(package), 4,
                           0, amrex::MFInfo().SetArena(amrex::The_Cpu_Arena()));
    amrex::MultiFab fine(package.fine_level->boxes,
                         lbm3d::SelectFineMapping(package), 4, 0,
                         amrex::MFInfo().SetArena(amrex::The_Cpu_Arena()));
    lbm3d::ReadInitialMacros(directory, coarse);
    lbm3d::ReadFineInitialMacros(directory, fine);
    std::array<amrex::Real, 4> const expected{1.125, 0.0125, -0.025, 0.05};
    CheckField(coarse, expected, package.boxes.numPts());
    CheckField(fine, expected, package.fine_level->boxes.numPts());
    amrex::Print() << "REFINEMENT_PACKAGE_PASS ranks="
                   << amrex::ParallelDescriptor::NProcs()
                   << " coarse_cells=" << package.boxes.numPts()
                   << " fine_cells=" << package.fine_level->boxes.numPts()
                   << '\n';
  }
  amrex::Finalize();
  return EXIT_SUCCESS;
}
