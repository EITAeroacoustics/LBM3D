#ifndef LBM3D_PREPROCESS_CAPACITY_H_
#define LBM3D_PREPROCESS_CAPACITY_H_

#include <string>

namespace amrex {
class AmrMesh;
}

namespace lbm3d {
struct SpongeDefinition;
namespace input {
class InputSession;
}
namespace preprocess {
struct EbSurface;

// Collective on the final layout. Enforce archive limits on both paths.
// Only --check-config reports capacity and audits the finest transport.
void CheckFieldCapacity(input::InputSession const& session,
                        amrex::AmrMesh const& mesh,
                        SpongeDefinition const& sponge,
                        std::string const& directory);
void CheckFinestTransport(input::InputSession const& session,
                          EbSurface const& surface, amrex::AmrMesh const& mesh);

} // namespace preprocess
} // namespace lbm3d
#endif
