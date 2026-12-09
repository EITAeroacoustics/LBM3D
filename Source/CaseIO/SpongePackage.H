#ifndef LBM3D_SPONGE_PACKAGE_H_
#define LBM3D_SPONGE_PACKAGE_H_

#include <memory>
#include <string>

namespace amrex {
class DistributionMapping;
class MultiFab;
} // namespace amrex

namespace lbm3d {

struct SpongeLayout;

// Read precomputed coefficients on the solver's current base-box mapping.
std::unique_ptr<amrex::MultiFab>
ReadSpongeStrength(std::string const& directory, SpongeLayout const& layout,
                   amrex::DistributionMapping const& base_mapping);

} // namespace lbm3d

#endif
