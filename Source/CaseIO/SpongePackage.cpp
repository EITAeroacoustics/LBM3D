#include "SpongePackage.H"

#include <SpongeLayout.H>

#include <AMReX_DistributionMapping.H>
#include <AMReX_MultiFab.H>
#include <AMReX_VisMF.H>

namespace lbm3d {

std::unique_ptr<amrex::MultiFab>
ReadSpongeStrength(std::string const& directory, SpongeLayout const& layout,
                   amrex::DistributionMapping const& base_mapping) {
  amrex::Vector<int> owners;
  owners.reserve(layout.parent_boxes.size());
  for (int parent : layout.parent_boxes) {
    owners.push_back(base_mapping[parent]);
  }
  auto field = std::make_unique<amrex::MultiFab>(
      layout.boxes, amrex::DistributionMapping(owners), 1, 0);
  amrex::VisMF::Read(*field, directory + "/SpongeStrength");
  return field;
}

} // namespace lbm3d
