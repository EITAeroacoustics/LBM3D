#include "Driver.H"

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <cmath>
#include <limits>
#include <utility>

using namespace amrex;

namespace lbm3d {

Driver::Driver(SolverParameters parameters, CaseDefinition case_definition,
               Geometry const& geometry, AmrInfo const& mesh_info,
               std::optional<GridLayout> grid_layout)
    : m_solver(parameters.nu, std::move(case_definition), geometry, mesh_info,
               std::move(grid_layout)),
      m_max_step(parameters.max_step.value_or(std::numeric_limits<int>::max())),
      m_stop_time(
          parameters.stop_time.value_or(std::numeric_limits<Real>::max())),
      m_wall_time_limit_s(parameters.wall_time_limit_s),
      m_progress_interval(parameters.progress_interval) {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_max_step >= 0,
                                   "max_step must be nonnegative.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(m_stop_time) &&
                                       m_stop_time > Real(0.0),
                                   "stop_time must be finite and positive.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(m_wall_time_limit_s) && m_wall_time_limit_s >= Real(0.0),
      "lbm3d.wall_time_limit_s must be finite and nonnegative.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      parameters.max_step || parameters.stop_time ||
          m_wall_time_limit_s > Real(0.0),
      "Set max_step, stop_time, or a positive lbm3d.wall_time_limit_s.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_progress_interval > 0,
                                   "lbm3d.progress_interval must be positive");

  Print() << "LBM_RUN_CONTROL max_step=" << m_max_step
          << " stop_time=" << m_stop_time
          << " wall_time_limit_s=" << m_wall_time_limit_s
          << " progress_interval=" << m_progress_interval << '\n';
}

void Driver::Run(std::function<void(LBM3D const&)> const& after_step,
                 PopulationStepCorrection* correction) {
  m_solver.InitData();
  Real const dt = m_solver.TimeStep();
  Real const wall_start = amrex::second();

  while (m_solver.Step() < m_max_step && m_solver.Time() < m_stop_time) {
    m_solver.AdvanceOneStep(correction);
    if (after_step) {
      after_step(m_solver);
    }

    int const step = m_solver.Step();
    bool const reached_stop_time = m_solver.Time() >= m_stop_time;
    Real elapsed = 0.0;
    bool reached_wall_limit = false;
    if (!reached_stop_time && m_wall_time_limit_s > 0.0) {
      elapsed = amrex::second() - wall_start;
      ParallelDescriptor::ReduceRealMax(elapsed);
      reached_wall_limit = elapsed >= m_wall_time_limit_s;
    }
    bool const report_progress = step == 1 || step % m_progress_interval == 0 ||
                                 step == m_max_step || reached_stop_time ||
                                 reached_wall_limit;
    if (report_progress) {
      Print() << "LBM STEP " << step << " ends."
              << " TIME = " << m_solver.Time() << " DT = " << dt << '\n';
    }

    if (reached_wall_limit) {
      Print() << "LBM wall time limit reached after " << elapsed
              << " s at step " << step << '\n';
      break;
    }
  }
}

} // namespace lbm3d
