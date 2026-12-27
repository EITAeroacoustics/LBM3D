#include "BlockArchive.H"
#include "FieldArchive.H"
#include "SpongePackageWriter.H"

#include <AMReX_Loop.H>
#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>

namespace lbm3d {

void WriteSpongeStrength(std::string const& directory,
                         SpongeLayout const& layout,
                         amrex::DistributionMapping const& base_mapping,
                         SpongeDefinition const& definition) {
  case_io::detail::WritePackageSponge(directory, layout, base_mapping,
                                      definition, false);
}

void case_io::detail::WritePackageSponge(
    std::string const& directory, SpongeLayout const& layout,
    amrex::DistributionMapping const& base_mapping,
    SpongeDefinition const& definition, bool vismf) {
  amrex::MultiFab field(layout.boxes, layout.Mapping(base_mapping), 1, 0);
#pragma omp parallel
  for (amrex::MFIter mfi(field, true); mfi.isValid(); ++mfi) {
    auto const values = field.array(mfi);
    amrex::LoopConcurrentOnCpu(
        mfi.tilebox(), [&](int i, int j, int k) noexcept {
          values(i, j, k, 0) = SpongeStrengthAt(definition, i, j, k);
        });
  }
  case_io::detail::WritePackageField(directory + "/SpongeStrength", field,
                                     vismf);
}

} // namespace lbm3d
