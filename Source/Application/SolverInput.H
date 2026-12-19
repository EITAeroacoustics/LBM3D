#ifndef LBM3D_SOLVER_INPUT_H_
#define LBM3D_SOLVER_INPUT_H_

#include "ModelOptions.H"
#include "SolverParameters.H"

namespace lbm3d {

// Input adapter for applications using AMReX ParmParse.
struct SolverInput {
  SolverParameters parameters;
  ModelOptions model;
  ModelOptions const& Model() const { return model; }
};
SolverInput ReadSolverInput();

} // namespace lbm3d

#endif
