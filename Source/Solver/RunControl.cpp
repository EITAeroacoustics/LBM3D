#include "RunControl.H"

#include <LBM3D.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <cmath>
#include <limits>

using namespace amrex;

namespace lbm3d {

namespace detail {

RunControl::RunControl(SolverParameters const& parameters)
    : m_max_step(parameters.max_step.value_or(std::numeric_limits<int>::max())),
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
          << " wall_check_interval=" << wall_check_interval
          << " progress_interval=" << m_progress_interval << '\n';
}

void RunControl::Start(int initial_step) {
  m_initial_step = initial_step;
  m_wall_start = amrex::second();
}

bool RunControl::ShouldAdvance(LBM3D const& solver) const {
  return solver.Step() < m_max_step && solver.Time() < m_stop_time;
}

bool RunControl::FinishStep(LBM3D const& solver) const {
  int const step = solver.Step();
  bool const reached_max_step = step >= m_max_step;
  bool const reached_stop_time = solver.Time() >= m_stop_time;
  Real elapsed = 0.0;
  bool reached_wall_limit = false;
  bool const check_wall_time =
      step - m_initial_step == 1 || step % wall_check_interval == 0;
  if (!reached_max_step && !reached_stop_time && m_wall_time_limit_s > 0.0 &&
      check_wall_time) {
    elapsed = amrex::second() - m_wall_start;
    ParallelDescriptor::ReduceRealMax(elapsed);
    reached_wall_limit = elapsed >= m_wall_time_limit_s;
  }
  bool const report_progress =
      step - m_initial_step == 1 || step % m_progress_interval == 0 ||
      reached_max_step || reached_stop_time || reached_wall_limit;
  if (report_progress) {
    Print() << "LBM STEP " << step << " ends."
            << " TIME = " << solver.Time() << " DT = " << solver.TimeStep()
            << '\n';
  }
  if (reached_wall_limit) {
    Print() << "LBM wall time limit reached after " << elapsed << " s at step "
            << step << '\n';
  }
  return reached_wall_limit;
}

} // namespace detail

} // namespace lbm3d
