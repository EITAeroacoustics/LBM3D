#ifndef LBM3D_DRIVER_H_
#define LBM3D_DRIVER_H_

#include "LBM3D.H"

#include <functional>
#include <limits>

namespace lbm3d {

// Owns one solver run: initialization, stopping rules, and step progress.
class Driver {
public:
  Driver(SolverParameters parameters, CaseDefinition case_definition);

  // Run collectively once on all MPI ranks. after_step runs on every rank;
  // callbacks must enter MPI collectives in the same order on every rank.
  void Run(std::function<void(LBM3D const&)> const& after_step = {});
  LBM3D const& Solver() const { return m_solver; }

private:
  LBM3D m_solver;
  int m_max_step = std::numeric_limits<int>::max();
  amrex::Real m_stop_time = std::numeric_limits<amrex::Real>::max();
  amrex::Real m_wall_time_limit_s = 0.0;
  int m_progress_interval = 100;
};

} // namespace lbm3d

#endif
