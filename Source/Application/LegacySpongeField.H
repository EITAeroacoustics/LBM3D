#ifndef LBM3D_LEGACY_SPONGE_FIELD_H_
#define LBM3D_LEGACY_SPONGE_FIELD_H_

#include <memory>

namespace amrex {
class Geometry;
class MultiFab;
} // namespace amrex

namespace lbm3d {

struct BoundaryConditions;
struct GridLayout;
struct LegacySpongeStrengths;

// Adapt historical x-width inputs to the core's sparse coefficient field.
std::shared_ptr<amrex::MultiFab const>
MakeLegacySpongeField(GridLayout const& layout, amrex::Geometry const& geometry,
                      BoundaryConditions const& boundary,
                      LegacySpongeStrengths const& strengths);

} // namespace lbm3d

#endif
