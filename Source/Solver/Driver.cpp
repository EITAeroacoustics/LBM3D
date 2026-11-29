#include "Driver.H"

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include <utility>

using namespace amrex;

namespace lbm3d {

Driver::Driver(ProblemInit problem_init)
  : m_solver(std::move(problem_init)) {
  ParmParse pp;
  pp.query("max_step", m_max_step);
  pp.query("stop_time", m_stop_time);
  ParmParse lbm_pp("lbm3d");
  lbm_pp.query("wall_time_limit_s", m_wall_time_limit_s);
  lbm_pp.query("mass_check_interval", m_mass_check_interval);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_mass_check_interval > 0,
      "lbm3d.mass_check_interval must be positive");

  Print() << " max_step = " << m_max_step << '\n';
  Print() << " stop_time = " << m_stop_time << '\n';
}

void Driver::Run(std::function<void(LBM3D const&)> const& after_step) {
  m_solver.InitData();
  Real const dt = m_solver.TimeStep();
  Real const wall_start = amrex::second();

  while (m_solver.Step() < m_max_step && m_solver.Time() < m_stop_time) {
    m_solver.AdvanceOneStep();
    if (after_step) { after_step(m_solver); }

    int const step = m_solver.Step();
    bool const reached_stop_time =
        m_solver.Time() >= m_stop_time - 1.e-6 * dt;
    Real elapsed = 0.0;
    bool reached_wall_limit = false;
    if (!reached_stop_time && m_wall_time_limit_s > 0.0) {
      elapsed = amrex::second() - wall_start;
      ParallelDescriptor::ReduceRealMax(elapsed);
      reached_wall_limit = elapsed >= m_wall_time_limit_s;
    }
    bool const check_mass = step == 1 ||
        step % m_mass_check_interval == 0 ||
        step == m_max_step || reached_stop_time || reached_wall_limit;
    if (check_mass) {
      Real const sum_rho = m_solver.MacroState().sum(0);
      Print() << "LBM STEP " << step << " ends."
              << " TIME = " << m_solver.Time() << " DT = " << dt
              << " Sum(Rho) = " << sum_rho << '\n';
    }

    if (reached_stop_time) { break; }
    if (reached_wall_limit) {
      Print() << "LBM wall time limit reached after " << elapsed
              << " s at step " << step << '\n';
      break;
    }
  }
}

} // namespace lbm3d
