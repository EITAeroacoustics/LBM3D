#include "Driver.H"

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <cmath>
#include <utility>

using namespace amrex;

namespace lbm3d {

Driver::Driver(CaseDefinition case_definition)
    : m_solver(std::move(case_definition)) {
  ParmParse pp;
  bool const has_step_limit = pp.query("max_step", m_max_step);
  bool const has_time_limit = pp.query("stop_time", m_stop_time);
  ParmParse lbm_pp("lbm3d");
  bool const has_wall_limit =
      lbm_pp.query("wall_time_limit_s", m_wall_time_limit_s);
  lbm_pp.query("progress_interval", m_progress_interval);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_max_step >= 0,
                                   "max_step must be nonnegative.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(m_stop_time) &&
                                       m_stop_time > Real(0.0),
                                   "stop_time must be finite and positive.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(m_wall_time_limit_s) && m_wall_time_limit_s >= Real(0.0),
      "lbm3d.wall_time_limit_s must be finite and nonnegative.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      has_step_limit || has_time_limit ||
          (has_wall_limit && m_wall_time_limit_s > Real(0.0)),
      "Set max_step, stop_time, or a positive lbm3d.wall_time_limit_s.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(m_progress_interval > 0,
                                   "lbm3d.progress_interval must be positive");

  Print() << " max_step = " << m_max_step << '\n';
  Print() << " stop_time = " << m_stop_time << '\n';
}

void Driver::Run(std::function<void(LBM3D const&)> const& after_step) {
  m_solver.InitData();
  Real const dt = m_solver.TimeStep();
  Real const wall_start = amrex::second();

  while (m_solver.Step() < m_max_step && m_solver.Time() < m_stop_time) {
    m_solver.AdvanceOneStep();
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

    if (reached_stop_time) {
      break;
    }
    if (reached_wall_limit) {
      Print() << "LBM wall time limit reached after " << elapsed
              << " s at step " << step << '\n';
      break;
    }
  }
}

} // namespace lbm3d
