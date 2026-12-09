#ifndef LBM3D_PACKAGE_SPONGE_INPUT_H_
#define LBM3D_PACKAGE_SPONGE_INPUT_H_

#include "LegacySpongeProfile.H"
#include "PackageSpongeMode.H"
#include "SolverInput.H"

namespace lbm3d {

struct PackageRunInput {
  SolverParameters solver;
  LegacySpongeStrengths legacy_sponge_strengths;
};

PackageRunInput ReadPackageRunInput(SpongeInputMode sponge_mode);
void PrintSpongeRunConfiguration(LoadedCasePackage const& package,
                                 LegacySpongeStrengths const& legacy_strengths,
                                 SpongeInputMode sponge_mode);

} // namespace lbm3d

#endif
