#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>

#include <BoundaryGridValidation.H>
#include <CaseData.H>
#include <CasePackage.H>
#include <CasePackageWriter.H>
#include <InitialMacroWriter.H>
#include <PreprocessCase.H>
#include <ReflectedTransportBoxWriter.H>
#include <ReflectedTransportMerge.H>
#include <ReflectedTransportPackage.H>

#include <filesystem>
#include <string>
#include <vector>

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
    if (refined_writer) {
      amrex::Box const coarse_region(amrex::IntVect(4), amrex::IntVect(11));
      amrex::BoxArray fine_boxes(amrex::refine(coarse_region, 2));
      fine_boxes.maxSize(8);
      std::vector<lbm3d::RefinedLevelInput> const levels{
          {coarse_region, fine_boxes, amrex::DistributionMapping(fine_boxes)}};
      lbm3d::WriteRefinedCasePackage(
          directory, geometry, boxes, mapping, levels,
          [](int, amrex::MultiFab& macros, amrex::Geometry const&) {
            macros.setVal(0.0);
            macros.setVal(1.0, 0, 1, 0);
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
                        package.boxes == boxes);
    amrex::MultiFab readback(package.boxes,
                             amrex::DistributionMapping(package.boxes), 4, 0);
    lbm3d::ReadInitialMacros(directory, readback);
    AMREX_ALWAYS_ASSERT(readback.min(0) == 1.0 && readback.max(0) == 1.0);
    for (int comp = 1; comp < 4; ++comp) {
      AMREX_ALWAYS_ASSERT(readback.min(comp) == 0.0 &&
                          readback.max(comp) == 0.0);
    }
    auto const sources =
        lbm3d::case_io::MergeTransportSourceFragments({}, {1.0, 1.0, 1.0});
    AMREX_ALWAYS_ASSERT(sources.empty());
    lbm3d::case_io::ReflectedTransportBoxData transport_box;
    transport_box.level = 0;
    transport_box.box_id = 0;
    transport_box.box_lower = {0, 0, 0};
    transport_box.box_upper = {0, 0, 0};
    transport_box.cell_size = {1.0, 1.0, 1.0};
    std::string const transport_directory = directory + "_transport";
    lbm3d::case_io::WriteReflectedTransportBox(transport_directory,
                                               transport_box);
    auto const transport =
        lbm3d::case_io::ReadReflectedTransportBox(transport_directory, 0, 0);
    AMREX_ALWAYS_ASSERT(transport.level == 0 && transport.box_id == 0 &&
                        transport.sources.empty());
    std::filesystem::remove_all(transport_directory);
    amrex::ParallelDescriptor::Barrier();
    if (amrex::ParallelDescriptor::IOProcessor()) {
      std::filesystem::remove_all(directory);
    }
    amrex::ParallelDescriptor::Barrier();
  }
  amrex::Finalize();
}
