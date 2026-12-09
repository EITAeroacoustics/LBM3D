#ifndef LBM3D_SOLVER_INPUT_H_
#define LBM3D_SOLVER_INPUT_H_

#include "SolverParameters.H"

namespace lbm3d {

struct LoadedCasePackage;

enum class SpongeInputMode { None, LegacyWidths, Precomputed };

// Input adapter for applications using AMReX ParmParse.
SolverParameters
ReadSolverParameters(SpongeInputMode sponge_mode = SpongeInputMode::None);
// Both package entry points use the same sponge input and run-log contract.
SpongeInputMode PackageSpongeInputMode(LoadedCasePackage const& package);
void PrintSpongeRunConfiguration(LoadedCasePackage const& package,
                                 SolverParameters const& parameters,
                                 SpongeInputMode sponge_mode);

} // namespace lbm3d

#endif
