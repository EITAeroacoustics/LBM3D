#ifndef LBM3D_DRIVER_H_
#define LBM3D_DRIVER_H_

#include "LBM3D.H"
#include "PopulationStepCorrection.H"
#include "SolverParameters.H"

#include <functional>
#include <optional>

namespace lbm3d {

// Owns one solver run: initialization, stopping rules, and step progress.
class Driver {
public:
  Driver(SolverParameters parameters, CaseDefinition case_definition,
         amrex::Geometry const& geometry, amrex::AmrInfo const& mesh_info,
         std::optional<GridLayout> grid_layout = std::nullopt);

  // Run collectively once on all MPI ranks. after_step runs on every rank;
  // callbacks must enter MPI collectives in the same order on every rank.
  void Run(std::function<void(LBM3D const&)> const& after_step = {},
           PopulationStepCorrection* correction = nullptr);
  LBM3D const& Solver() const { return m_solver; }

private:
  LBM3D m_solver;
  int m_max_step;
  amrex::Real m_stop_time;
  amrex::Real m_wall_time_limit_s;
  int m_progress_interval;
};

} // namespace lbm3d

#endif
