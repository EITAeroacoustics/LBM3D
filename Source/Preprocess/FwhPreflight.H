#ifndef LBM3D_FWH_PREFLIGHT_H_
#define LBM3D_FWH_PREFLIGHT_H_
#include "FwhGeometry.H"
#include "PreprocessGrid.H"
#include <SpongeData.H>
#include <SurfelData.H>
#include <CasePackage.H>
#include <InputSession.H>
#include <iosfwd>

namespace lbm3d::preprocess::fwh {
using Mask = std::vector<std::array<int, 3>>;
using Masks = std::vector<Mask>;
void RecordSolid(Mask& mask, std::vector<SurfelBoxData> const& fluid);
Surface Composite(input::FwhSurface const&, InitialGrid const&);
Surface Resolve(input::FwhSurface const&, InitialGrid const&,
                SpongeDefinition const&, Masks const&, std::ostream&);
std::vector<FwhEntry> Process(input::InputSession const&, InitialGrid const&,
                              SpongeDefinition const&, Masks const&,
                              std::string const& directory);
} // namespace lbm3d::preprocess::fwh
#endif
