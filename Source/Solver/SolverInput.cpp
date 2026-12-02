#include "SolverInput.H"

#include <AMReX_ParmParse.H>

namespace lbm3d {

SolverParameters ReadSolverParameters(amrex::Real nu) {
  SolverParameters parameters;
  parameters.nu = nu;
  amrex::ParmParse pp;
  int max_step;
  if (pp.query("max_step", max_step)) {
    parameters.max_step = max_step;
  }
  amrex::Real stop_time;
  if (pp.query("stop_time", stop_time)) {
    parameters.stop_time = stop_time;
  }
  amrex::ParmParse lbm_pp("lbm3d");
  lbm_pp.query("wall_time_limit_s", parameters.wall_time_limit_s);
  lbm_pp.query("progress_interval", parameters.progress_interval);
  return parameters;
}

SolverParameters ReadSolverParameters() {
  amrex::Real nu = default_nu;
  amrex::ParmParse("physics").query("nu", nu);
  return ReadSolverParameters(nu);
}

} // namespace lbm3d
