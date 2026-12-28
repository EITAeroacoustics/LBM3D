#include "FieldArchive.H"
#include "CasePackage.H"
#include "CasePackagePrivate.H"
#include "SpongePackage.H"

#include <SpongeLayout.H>

#include <AMReX_DistributionMapping.H>
#include <AMReX_MultiFab.H>

namespace lbm3d {

static std::unique_ptr<amrex::MultiFab>
ReadSponge(std::string const& directory, SpongeLayout const& layout,
           amrex::DistributionMapping const& base_mapping, bool vismf) {
  auto field = std::make_unique<amrex::MultiFab>(
      layout.boxes, layout.Mapping(base_mapping), 1, 0);
  case_io::detail::ReadPackageField(directory, "SpongeStrength", *field, vismf);
  return field;
}

std::unique_ptr<amrex::MultiFab>
ReadSpongeStrength(std::string const& directory, SpongeLayout const& layout,
                   amrex::DistributionMapping const& base_mapping) {
  using namespace case_io::detail;
  return ReadSponge(directory, layout, base_mapping,
                    ReadCaseVersion(directory) == case_version_vismf);
}

std::unique_ptr<amrex::MultiFab>
CaseFiles::ReadSpongeStrength(SpongeLayout const& layout,
                              amrex::DistributionMapping const& mapping) const {
  AMREX_ALWAYS_ASSERT(!directory.empty());
  return ReadSponge(directory, layout, mapping, vismf);
}

} // namespace lbm3d
