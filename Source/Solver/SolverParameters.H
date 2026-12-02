#ifndef LBM3D_SOLVER_PARAMETERS_H_
#define LBM3D_SOLVER_PARAMETERS_H_

#include <AMReX_REAL.H>

#include <optional>

namespace lbm3d {

// Approximate sea-level air kinematic viscosity at 15 C, in m^2/s.
inline constexpr amrex::Real default_nu = 1.4e-5;

struct SolverParameters {
  amrex::Real nu = default_nu;
  std::optional<int> max_step;
  std::optional<amrex::Real> stop_time;
  amrex::Real wall_time_limit_s = 0.0;
  int progress_interval = 100;
};

} // namespace lbm3d

#endif
