#ifndef LBM3D_SOLVER_INPUT_H_
#define LBM3D_SOLVER_INPUT_H_

#include "SolverParameters.H"

namespace lbm3d {

// Input adapter for applications using AMReX ParmParse.
SolverParameters ReadSolverParameters();
// Package-backed runs take viscosity from the case package.
SolverParameters ReadSolverParameters(amrex::Real nu);

} // namespace lbm3d

#endif
