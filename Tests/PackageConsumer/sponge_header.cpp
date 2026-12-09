#include <SpongePackage.H>

// Compile an actual owner of the returned MultiFab with this header alone.
void CheckSpongeHeader(std::string const& directory,
                       lbm3d::SpongeLayout const& layout,
                       amrex::DistributionMapping const& mapping) {
  auto field = lbm3d::ReadSpongeStrength(directory, layout, mapping);
}
