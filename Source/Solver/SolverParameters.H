#ifndef LBM3D_SOLVER_PARAMETERS_H_
#define LBM3D_SOLVER_PARAMETERS_H_

#include <CaseDefinition.H>

#include <optional>

namespace lbm3d {

struct SolverParameters {
  amrex::Real nu = default_nu;
  std::optional<int> max_step;
  std::optional<amrex::Real> stop_time;
  amrex::Real wall_time_limit_s = 0.0;
  int progress_interval = 100;
};

} // namespace lbm3d

#endif
