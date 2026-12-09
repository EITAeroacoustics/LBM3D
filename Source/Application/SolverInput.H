#ifndef LBM3D_SOLVER_INPUT_H_
#define LBM3D_SOLVER_INPUT_H_

#include "SolverParameters.H"

namespace lbm3d {

enum class SpongeInputMode { None, LegacyWidths, Precomputed };

// Input adapter for applications using AMReX ParmParse.
SolverParameters
ReadSolverParameters(SpongeInputMode sponge_mode = SpongeInputMode::None);

} // namespace lbm3d

#endif
