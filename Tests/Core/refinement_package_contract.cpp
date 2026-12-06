#include <CasePackage.H>

#include <AMReX.H>
#include <AMReX_Arena.H>
#include <AMReX_BoxIterator.H>
#include <AMReX_MFIter.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <mpi.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>

namespace {

std::uint64_t Mix(std::uint64_t hash, std::uint64_t value) {
  return (hash ^ value) * 1099511628211ULL;
}

std::uint64_t Bits(amrex::Real value) {
  static_assert(sizeof(amrex::Real) == sizeof(std::uint64_t));
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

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

std::uint64_t CheckFiniteField(amrex::MultiFab const& field,
                               amrex::Long expected_cells) {
  amrex::Long local_cells = 0;
  amrex::Long local_errors = 0;
  std::uint64_t local_hash = 0;
  for (amrex::MFIter mfi(field, false); mfi.isValid(); ++mfi) {
    auto const values = field.const_array(mfi);
    for (amrex::BoxIterator cell(mfi.validbox()); cell.ok(); ++cell) {
      amrex::IntVect const& index = cell();
      ++local_cells;
      std::uint64_t cell_hash = 14695981039346656037ULL;
      for (int axis = 0; axis < 3; ++axis) {
        cell_hash = Mix(cell_hash, static_cast<std::uint64_t>(index[axis]));
      }
      local_errors +=
          !(std::isfinite(values(index, 0)) && values(index, 0) > 0.0);
      for (int component = 0; component < 4; ++component) {
        if (component > 0) {
          local_errors += !std::isfinite(values(index, component));
        }
        cell_hash = Mix(cell_hash, Bits(values(index, component)));
      }
      local_hash ^= cell_hash;
    }
  }
  amrex::ParallelDescriptor::ReduceLongSum(local_cells);
  amrex::ParallelDescriptor::ReduceLongSum(local_errors);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      local_cells == expected_cells && local_errors == 0,
      "Refined package contains invalid distributed macro fields.");
  std::uint64_t global_hash = 0;
  BL_MPI_REQUIRE(MPI_Allreduce(&local_hash, &global_hash, 1, MPI_UINT64_T,
                               MPI_BXOR,
                               amrex::ParallelDescriptor::Communicator()));
  return global_hash;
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
    amrex::Long surfel_directions = 0;
    amrex::Long surfel_fluid_cells = 0;
    amrex::Real composite_solid_volume = 0.0;
    for (int level = 0; level < lbm3d::LevelCount(package); ++level) {
      auto const& boxes = lbm3d::LevelBoxes(package, level);
      auto const mapping = lbm3d::SelectLevelMapping(package, level);
      amrex::MultiFab field(boxes, mapping, 4, 0,
                            amrex::MFInfo().SetArena(amrex::The_Cpu_Arena()));
      lbm3d::ReadLevelInitialMacros(directory, level, field);
      std::uint64_t macro_hash = 0;
      if (package.has_surfels) {
        macro_hash = CheckFiniteField(field, boxes.numPts());
      } else {
        CheckField(field, expected, boxes.numPts());
      }
      cell_counts << " level" << level << "_cells=" << boxes.numPts();
      if ((package.version == "LBM3D_CASE_V12" ||
           package.version == "LBM3D_CASE_V13" ||
           package.version == "LBM3D_CASE_V14") &&
          package.has_surfels) {
        cell_counts << " level" << level << "_macro_hash=" << std::hex
                    << macro_hash << std::dec;
        auto local_boxes =
            lbm3d::ReadRefinedFluidBoxes(directory, package, level, mapping);
        amrex::Long local_box_count = local_boxes.size();
        amrex::Long local_directions = 0;
        amrex::Long local_fluid_cells = 0;
        amrex::Real local_solid_volume = 0.0;
        auto const geometry = lbm3d::LevelGeometry(package, level);
        amrex::Real const cell_volume =
            geometry.CellSize(0) * geometry.CellSize(1) * geometry.CellSize(2);
        for (auto const& box : local_boxes) {
          local_directions += box.directions.size();
          local_fluid_cells += box.fluid_cells.size();
          for (auto const& fluid : box.fluid_cells) {
            local_solid_volume += cell_volume - fluid.volume;
          }
        }
        amrex::ParallelDescriptor::ReduceLongSum(local_box_count);
        amrex::ParallelDescriptor::ReduceLongSum(local_directions);
        amrex::ParallelDescriptor::ReduceLongSum(local_fluid_cells);
        amrex::ParallelDescriptor::ReduceRealSum(local_solid_volume);
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
            local_box_count == boxes.size() &&
                (level + 1 == lbm3d::LevelCount(package) ||
                 local_directions == 0),
            "Sparse effective fluid records must cover each box and only the "
            "finest level may contain Surfel directions.");
        surfel_directions += local_directions;
        surfel_fluid_cells += local_fluid_cells;
        composite_solid_volume += local_solid_volume;
        cell_counts << " level" << level << "_fluid_cells=" << local_fluid_cells
                    << " level" << level
                    << "_solid_volume=" << std::setprecision(17)
                    << local_solid_volume;
      }
    }
    if (package.has_surfels && package.version == "LBM3D_CASE_V11") {
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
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
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
        !package.has_surfels || surfel_directions > 0,
        "Refined Surfel package has no surface directions.");
    std::ostringstream summary;
    summary << "REFINEMENT_PACKAGE_PASS ranks="
            << amrex::ParallelDescriptor::NProcs()
            << " levels=" << lbm3d::LevelCount(package) << cell_counts.str()
            << " surfel_level=" << package.surfel_level
            << " surfel_directions=" << surfel_directions
            << " surfel_fluid_cells=" << surfel_fluid_cells;
    if (package.version == "LBM3D_CASE_V12" ||
        package.version == "LBM3D_CASE_V13" ||
        package.version == "LBM3D_CASE_V14") {
      summary << std::setprecision(17)
              << " composite_solid_volume=" << composite_solid_volume;
    }
    amrex::Print() << summary.str() << '\n';
  }
  amrex::Finalize();
  return EXIT_SUCCESS;
}
