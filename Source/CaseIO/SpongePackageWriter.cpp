#include "BlockArchive.H"
#include "SpongePackageWriter.H"

#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>

namespace lbm3d {

void WriteSpongeStrength(std::string const& directory,
                         SpongeLayout const& layout,
                         amrex::DistributionMapping const& base_mapping,
                         SpongeDefinition const& definition) {
  amrex::MultiFab field(layout.boxes, layout.Mapping(base_mapping), 1, 0);
  for (amrex::MFIter mfi(field, false); mfi.isValid(); ++mfi) {
    amrex::Box const& box = mfi.validbox();
    auto const values = field[mfi].array();
    for (int k = box.smallEnd(2); k <= box.bigEnd(2); ++k) {
      for (int j = box.smallEnd(1); j <= box.bigEnd(1); ++j) {
        for (int i = box.smallEnd(0); i <= box.bigEnd(0); ++i) {
          values(i, j, k, 0) = SpongeStrengthAt(definition, i, j, k);
        }
      }
    }
  }
  case_io::WriteField(directory + "/SpongeStrength", field);
}

} // namespace lbm3d
