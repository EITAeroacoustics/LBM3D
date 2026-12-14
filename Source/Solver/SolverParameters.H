#ifndef LBM3D_SOLVER_PARAMETERS_H_
#define LBM3D_SOLVER_PARAMETERS_H_

#include <AMReX_REAL.H>

#include <optional>

namespace lbm3d {

// Deterministic end of the coarse-step window. A wall deadline may end it
// earlier.
struct StopPlan {
  int limit;
  int end;
  char const* reason;
  bool KnownEnd() const { return reason != nullptr; }
};

struct SolverParameters {
  explicit SolverParameters(amrex::Real viscosity) : nu(viscosity) {}

  amrex::Real nu;
  std::optional<amrex::Real> smagorinsky_cs;
  // Zero selects resolved boundaries. Spalding counts inward from each wall.
  int spalding_layer = 0;
  std::optional<int> max_step;
  std::optional<amrex::Real> stop_time;
  // Shared by the driver and output planning, including restarted runs.
  static constexpr int wall_check_interval = 4;
  static bool WallTimeCheckDue(int start, int step) noexcept {
    return step > start &&
           (step - start == 1 || step % wall_check_interval == 0);
  }
  amrex::Real wall_time_limit_s = 0.0;
  int progress_interval = 100;
  StopPlan PlanStop(int levels, amrex::Real dt, int start = 0) const;
};

} // namespace lbm3d

#endif
