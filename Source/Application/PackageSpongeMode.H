#ifndef LBM3D_PACKAGE_SPONGE_MODE_H_
#define LBM3D_PACKAGE_SPONGE_MODE_H_

#include <CasePackage.H>

namespace lbm3d {

enum class SpongeInputMode { None, LegacyWidths, Precomputed };

inline SpongeInputMode
PackageSpongeInputMode(LoadedCasePackage const& package) {
  if (!package.sponge_layout.boxes.empty()) {
    return SpongeInputMode::Precomputed;
  }
  if (package.boundary.inlet_sponge_width_cells > 0 ||
      package.boundary.outlet_sponge_width_cells > 0) {
    return SpongeInputMode::LegacyWidths;
  }
  return SpongeInputMode::None;
}

} // namespace lbm3d

#endif
