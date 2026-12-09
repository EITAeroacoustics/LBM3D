#ifndef LBM3D_PACKAGE_SPONGE_INPUT_H_
#define LBM3D_PACKAGE_SPONGE_INPUT_H_

#include "LegacySpongeProfile.H"
#include "SolverInput.H"

namespace lbm3d {

struct LoadedCasePackage;

enum class SpongeInputMode { None, LegacyWidths, Precomputed };

struct PackageRunInput {
  SolverParameters solver;
  SpongeStrengths legacy_sponge_strengths;
};

PackageRunInput ReadPackageRunInput(SpongeInputMode sponge_mode);
SpongeInputMode PackageSpongeInputMode(LoadedCasePackage const& package);
void PrintSpongeRunConfiguration(LoadedCasePackage const& package,
                                 SpongeStrengths const& legacy_strengths,
                                 SpongeInputMode sponge_mode);

} // namespace lbm3d

#endif
