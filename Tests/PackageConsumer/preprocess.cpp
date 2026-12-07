#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>

#include <CasePackage.H>
#include <CasePackageWriter.H>
#include <InitialMacroWriter.H>
#include <PreprocessCase.H>

#include <filesystem>
#include <string>

int main(int argc, char* argv[]) {
  amrex::Initialize(argc, argv);
  {
    std::string directory;
    amrex::ParmParse("package").get("path", directory);
    if (amrex::ParallelDescriptor::IOProcessor()) {
      std::filesystem::remove_all(directory);
    }
    amrex::ParallelDescriptor::Barrier();

    amrex::Box const domain(amrex::IntVect(0), amrex::IntVect(15));
    amrex::RealBox const bounds(0.0, 0.0, 0.0, 16.0, 16.0, 16.0);
    amrex::Array<int, 3> const periodic{1, 1, 1};
    amrex::Geometry const geometry(domain, bounds, 0, periodic);
    amrex::BoxArray boxes(domain);
    boxes.maxSize(8);
    amrex::DistributionMapping const mapping(boxes);
    amrex::MultiFab macro_field(boxes, mapping, 4, 0);
    lbm3d::PreprocessCase definition;
    definition.initial_condition = [](lbm3d::InitialMacroWriter& writer) {
      writer.Fill([](int, int, int) noexcept {
        return lbm3d::MacroscopicState{1.0, 0.0, 0.0, 0.0};
      });
    };
    lbm3d::InitialMacroWriter writer(macro_field, geometry);
    definition.initial_condition(writer);

    lbm3d::WriteCasePackage(directory, geometry, macro_field,
                            definition.boundary, definition.uniform_body_force,
                            amrex::IntVect(8), amrex::IntVect(8), true);
    auto const package = lbm3d::ReadCasePackage(directory);
    AMREX_ALWAYS_ASSERT(package.units == "dimensionless" &&
                        package.boxes == boxes);
    amrex::MultiFab readback(package.boxes, lbm3d::SelectCaseMapping(package),
                             4, 0);
    lbm3d::ReadInitialMacros(directory, readback);
    AMREX_ALWAYS_ASSERT(readback.min(0) == 1.0 && readback.max(0) == 1.0);
    for (int comp = 1; comp < 4; ++comp) {
      AMREX_ALWAYS_ASSERT(readback.min(comp) == 0.0 &&
                          readback.max(comp) == 0.0);
    }
    amrex::ParallelDescriptor::Barrier();
    if (amrex::ParallelDescriptor::IOProcessor()) {
      std::filesystem::remove_all(directory);
    }
    amrex::ParallelDescriptor::Barrier();
  }
  amrex::Finalize();
}
