#ifndef LBM3D_SOLVER_PARAMETERS_H_
#define LBM3D_SOLVER_PARAMETERS_H_

#include <AMReX_REAL.H>

#include <optional>

namespace lbm3d {

struct SolverParameters {
  // Approximate sea-level air kinematic viscosity at 15 C, in m^2/s.
  amrex::Real nu = 1.4e-5;
  std::optional<int> max_step;
  std::optional<amrex::Real> stop_time;
  amrex::Real wall_time_limit_s = 0.0;
  int progress_interval = 100;
};

} // namespace lbm3d

#endif
