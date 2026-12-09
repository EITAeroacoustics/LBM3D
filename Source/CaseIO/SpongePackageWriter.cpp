#include "SpongePackageWriter.H"

#include <AMReX_MFIter.H>
#include <AMReX_MultiFab.H>
#include <AMReX_VisMF.H>

namespace lbm3d {

void WriteSpongeStrength(std::string const& directory,
                         SpongeLayout const& layout,
                         amrex::DistributionMapping const& base_mapping,
                         SpongeDefinition const& definition) {
  amrex::Vector<int> owners;
  owners.reserve(layout.parent_boxes.size());
  for (int parent : layout.parent_boxes) {
    owners.push_back(base_mapping[parent]);
  }
  amrex::MultiFab field(layout.boxes, amrex::DistributionMapping(owners), 1, 0);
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
  amrex::VisMF::Write(field, directory + "/SpongeStrength");
}

} // namespace lbm3d
