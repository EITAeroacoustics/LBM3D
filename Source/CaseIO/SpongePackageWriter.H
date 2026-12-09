#ifndef LBM3D_SPONGE_PACKAGE_WRITER_H_
#define LBM3D_SPONGE_PACKAGE_WRITER_H_

#include <SpongeData.H>

#include <AMReX_DistributionMapping.H>

#include <string>

namespace lbm3d {

void WriteSpongeStrength(std::string const& directory,
                         SpongeLayout const& layout,
                         amrex::DistributionMapping const& base_mapping,
                         SpongeDefinition const& definition);

} // namespace lbm3d

#endif
