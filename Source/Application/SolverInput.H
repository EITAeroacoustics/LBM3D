#ifndef LBM3D_SOLVER_INPUT_H_
#define LBM3D_SOLVER_INPUT_H_

#include "SolverParameters.H"

namespace lbm3d {

// Input adapter for applications using AMReX ParmParse.
SolverParameters ReadSolverParameters(bool precomputed_sponge = false);

} // namespace lbm3d

#endif
