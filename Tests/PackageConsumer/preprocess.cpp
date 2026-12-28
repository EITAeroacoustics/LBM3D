#include <AMReX.H>
#include <mpi.h>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>

#include <BoundaryGridValidation.H>
#include <CaseData.H>
#include <CasePackage.H>
#include <CasePackageWriter.H>
#include <EbPackageWriter.H>
#include <InitialMacroWriter.H>
#include <PreprocessCase.H>

#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <unistd.h>
#include <string>
#include <type_traits>
#include <vector>

// EB2 publication includes both routing and sampling metadata.
using EbWriter = void (*)(std::string const&, int, int, amrex::Geometry const&,
                          amrex::BoxArray const&,
                          amrex::DistributionMapping const&,
                          std::vector<lbm3d::case_io::EbBlock> const&,
                          std::string const&);
static_assert(
    std::is_same_v<decltype(&lbm3d::WriteEbBlocksWithSamples), EbWriter>);

int main(int argc, char* argv[]) {
  int provided = MPI_THREAD_SINGLE;
  if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided) !=
      MPI_SUCCESS)
    return 1;
  if (provided < MPI_THREAD_FUNNELED) {
    MPI_Abort(MPI_COMM_WORLD, 1);
    return 1;
  }
  amrex::Initialize(argc, argv);
  {
    // Use package.path as a prefix. Keep existing packages and failed runs.
    namespace pd = amrex::ParallelDescriptor;
    std::string scratch;
    amrex::ParmParse("package").get("path", scratch);
    scratch += ".XXXXXX";
    if (pd::IOProcessor() && !::mkdtemp(scratch.data()))
      amrex::Abort("Cannot create consumer test directory " + scratch);
    pd::Bcast(scratch.data(), int(scratch.size()), pd::IOProcessorNumber());
    std::string const directory = scratch + "/case";

    amrex::Box const domain(amrex::IntVect(0), amrex::IntVect(15));
    amrex::RealBox const bounds(0.0, 0.0, 0.0, 16.0, 16.0, 16.0);
    amrex::Array<int, 3> const periodic{1, 1, 1};
    amrex::Geometry const geometry(domain, bounds, 0, periodic);
    amrex::BoxArray boxes(domain);
    boxes.maxSize(8);
    amrex::DistributionMapping const mapping(boxes);
    amrex::MultiFab macro_field(boxes, mapping, 4, 0);
    lbm3d::PreprocessCase definition;
    AMREX_ALWAYS_ASSERT(
        lbm3d::BoundaryDomainValid(definition.boundary, domain) &&
        lbm3d::BoundaryLayoutValid(definition.boundary, domain, boxes));
    auto open_boundary = definition.boundary;
    open_boundary.lo[0] = lbm3d::BoundaryCondition::VelocityInlet;
    open_boundary.hi[0] = lbm3d::BoundaryCondition::DensityOutlet;
    amrex::BoxArray one_cell_boxes(domain);
    one_cell_boxes.maxSize(1);
    AMREX_ALWAYS_ASSERT(
        !lbm3d::BoundaryLayoutValid(open_boundary, domain, one_cell_boxes));
    definition.initial_condition = [](lbm3d::InitialMacroWriter& writer) {
      writer.Fill([](int, int, int) noexcept {
        return lbm3d::MacroscopicState{1.0, 0.0, 0.0, 0.0};
      });
    };
    lbm3d::InitialMacroWriter writer(macro_field, geometry);
    definition.initial_condition(writer);

    bool refined_writer = false;
    amrex::ParmParse("test").query("refined_writer", refined_writer);
    bool fail_fill = false;
    amrex::ParmParse("test").query("fail_fill", fail_fill);
    refined_writer = refined_writer || fail_fill;
    if (refined_writer) {
      amrex::Box const coarse_region(amrex::IntVect(4), amrex::IntVect(11));
      amrex::BoxArray fine_boxes(amrex::refine(coarse_region, 2));
      fine_boxes.maxSize(8);
      std::vector<lbm3d::RefinedLevelInput> const levels{
          {coarse_region, fine_boxes, amrex::DistributionMapping(fine_boxes)}};
      if (fail_fill) {
        AMREX_ALWAYS_ASSERT(pd::NProcs() == 2);
        std::string failure;
        try {
          lbm3d::WriteRefinedCasePackage(
              scratch + "/failed", geometry, boxes, mapping, levels,
              [](int level, amrex::MultiFab& macros, amrex::Geometry const&) {
                if (level == 1 && pd::MyProc() == 1)
                  throw std::runtime_error("injected fill failure");
                macros.setVal(0.0);
                macros.setVal(1.0, 0, 1, 0);
              },
              definition.boundary, definition.uniform_body_force,
              amrex::IntVect(8), amrex::IntVect(8));
        } catch (std::runtime_error const& e) {
          failure = e.what();
        }
        pd::Barrier();
        AMREX_ALWAYS_ASSERT(failure == "fill_macros level=1 on rank 1: "
                                       "injected fill failure");
        AMREX_ALWAYS_ASSERT(
            !std::filesystem::exists(scratch + "/failed/Header"));
        AMREX_ALWAYS_ASSERT(
            !std::filesystem::exists(scratch + "/failed/Manifest"));
        AMREX_ALWAYS_ASSERT(
            !std::filesystem::exists(scratch + "/failed/Complete"));
      }
      lbm3d::WriteRefinedCasePackage(
          directory, geometry, boxes, mapping, levels,
          [](int level, amrex::MultiFab& macros, amrex::Geometry const&) {
            macros.setVal(0.0);
            macros.setVal(level == 0 ? 1.0 : 1.125, 0, 1, 0);
          },
          definition.boundary, definition.uniform_body_force, amrex::IntVect(8),
          amrex::IntVect(8));
    } else {
      lbm3d::WriteCasePackage(
          directory, geometry, macro_field, definition.boundary,
          definition.uniform_body_force, amrex::IntVect(8), amrex::IntVect(8));
    }
    auto const package = lbm3d::ReadCasePackage(directory);
    AMREX_ALWAYS_ASSERT(package.units == "dimensionless" &&
                        package.boxes == boxes &&
                        lbm3d::LevelCount(package) == (refined_writer ? 2 : 1));
    for (int level = 0; level < lbm3d::LevelCount(package); ++level) {
      auto const& grid = lbm3d::LevelBoxes(package, level);
      amrex::MultiFab readback(grid, amrex::DistributionMapping(grid), 4, 0);
      if (refined_writer)
        lbm3d::ReadLevelInitialMacros(directory, level, readback);
      else
        lbm3d::ReadInitialMacros(directory, readback);
      double const density = level == 0 ? 1.0 : 1.125;
      AMREX_ALWAYS_ASSERT(readback.min(0) == density &&
                          readback.max(0) == density);
      for (int comp = 1; comp < 4; ++comp) {
        AMREX_ALWAYS_ASSERT(readback.min(comp) == 0.0 &&
                            readback.max(comp) == 0.0);
      }
    }
    pd::Barrier();
    if (pd::IOProcessor()) {
      std::filesystem::remove_all(scratch);
    }
    pd::Barrier();
  }
  amrex::Finalize();
  return MPI_Finalize() == MPI_SUCCESS ? 0 : 1;
}
