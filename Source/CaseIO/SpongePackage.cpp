#include "FieldArchive.H"
#include "SpongePackage.H"

#include <SpongeLayout.H>

#include <AMReX_DistributionMapping.H>
#include <AMReX_MultiFab.H>

namespace lbm3d {

std::unique_ptr<amrex::MultiFab>
ReadSpongeStrength(std::string const& directory, SpongeLayout const& layout,
                   amrex::DistributionMapping const& base_mapping) {
  auto field = std::make_unique<amrex::MultiFab>(
      layout.boxes, layout.Mapping(base_mapping), 1, 0);
  case_io::detail::ReadPackageField(directory, "SpongeStrength", *field);
  return field;
}

} // namespace lbm3d
