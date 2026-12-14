#ifndef LBM3D_SOLVER_INPUT_H_
#define LBM3D_SOLVER_INPUT_H_

#include "SolverParameters.H"

namespace lbm3d {

// Input adapter for applications using AMReX ParmParse.
enum class WallModel { Resolved, Spalding, EbSpalding };
struct SolverInput {
  SolverParameters parameters;
  WallModel wall;
};
SolverInput ReadSolverInput();
inline SolverParameters ReadSolverParameters() {
  return ReadSolverInput().parameters;
}

} // namespace lbm3d

#endif
