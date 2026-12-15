#ifndef LBM3D_SOLVER_INPUT_H_
#define LBM3D_SOLVER_INPUT_H_

#include "ModelOptions.H"
#include "SolverParameters.H"

namespace lbm3d {

// Input adapter for applications using AMReX ParmParse.
struct SolverInput {
  SolverParameters parameters;
  WallModel wall;

  ModelOptions Model() const {
    return {parameters.smagorinsky_cs, wall, parameters.spalding_layer};
  }
};
SolverInput ReadSolverInput();
inline SolverParameters ReadSolverParameters() {
  return ReadSolverInput().parameters;
}

} // namespace lbm3d

#endif
