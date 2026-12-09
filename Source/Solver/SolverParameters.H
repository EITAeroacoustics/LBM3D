#ifndef LBM3D_SOLVER_PARAMETERS_H_
#define LBM3D_SOLVER_PARAMETERS_H_

#include <AMReX_REAL.H>
#include <LegacySpongeProfile.H>

#include <optional>

namespace lbm3d {

struct SolverParameters {
  explicit SolverParameters(amrex::Real viscosity) : nu(viscosity) {}

  amrex::Real nu;
  SpongeStrengths sponge_strengths;
  std::optional<int> max_step;
  std::optional<amrex::Real> stop_time;
  amrex::Real wall_time_limit_s = 0.0;
  int progress_interval = 100;
};

} // namespace lbm3d

#endif
