#ifndef LBM3D_SOLVER_INPUT_H_
#define LBM3D_SOLVER_INPUT_H_

#include "SolverParameters.H"

namespace lbm3d {

// Input adapter for applications using AMReX ParmParse.
SolverParameters ReadSolverParameters();
bool EbSpaldingEnabled();

// Report the threshold reached by the last completed coarse step.
inline char const* StopReason(SolverParameters const& parameters, int step,
                              double time) {
  if (parameters.max_step && step >= *parameters.max_step)
    return "max_steps";
  if (parameters.stop_time && time >= *parameters.stop_time)
    return "simulation_time";
  return "wall_time";
}

} // namespace lbm3d

#endif
