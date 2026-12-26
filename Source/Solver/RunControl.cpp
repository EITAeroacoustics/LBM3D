#include "RunControl.H"
#include <FixedLevelClock.H>

#include <LBM3D.H>

#include <AMReX.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

#include <cmath>
#include <iomanip>
#include <limits>

using namespace amrex;

namespace lbm3d {

StopPlan SolverParameters::PlanStop(int levels, Real dt, int start) const {
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(dt) && dt > 0,
                                   "Invalid fixed hierarchy clock.");
  int const limit = detail::MaxCoarseStep(levels);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      !max_step || *max_step <= limit,
      "max_step would overflow the finest-level int step count.");
  int end = max_step.value_or(limit);
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(start >= 0 && start <= end,
                                   "max_step precedes restart step.");
  // Match Time() even when division would round across a step boundary.
  char const* reason = max_step ? "max_steps" : nullptr;
  if (stop_time) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(*stop_time) &&
                                         *stop_time > 0,
                                     "stop_time must be finite and positive.");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(start * dt <= *stop_time,
                                     "stop_time precedes restart time.");
    if (end * dt >= *stop_time) {
      int lo = start;
      int hi = end;
      while (lo < hi) {
        int const mid = lo + (hi - lo) / 2;
        if (mid * dt < *stop_time)
          lo = mid + 1;
        else
          hi = mid;
      }
      if (!max_step || lo < end)
        reason = "simulation_time";
      end = lo;
    } else
      AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
          max_step.has_value(),
          "run.stop_simulation_time would overflow the finest-level int step "
          "count. Reduce the target or set a reachable run.max_steps.");
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      reason || start < limit,
      "Reached the finest-level int step-count limit before wall time.");
  return {limit, end, reason};
}

namespace detail {

RunControl::RunControl(SolverParameters const& parameters)
    : m_parameters(parameters) {
  int const max_step =
      parameters.max_step.value_or(std::numeric_limits<int>::max());
  Real const stop_time =
      parameters.stop_time.value_or(std::numeric_limits<Real>::max());
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(max_step >= 0,
                                   "max_step must be nonnegative.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(std::isfinite(stop_time) &&
                                       stop_time > Real(0.0),
                                   "stop_time must be finite and positive.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      std::isfinite(parameters.wall_time_limit_s) &&
          parameters.wall_time_limit_s >= Real(0.0),
      "lbm3d.wall_time_limit_s must be finite and nonnegative.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      parameters.max_step || parameters.stop_time ||
          parameters.wall_time_limit_s > Real(0.0),
      "Set max_step, stop_time, or a positive lbm3d.wall_time_limit_s.");
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(parameters.progress_interval > 0,
                                   "lbm3d.progress_interval must be positive");

  Print() << std::setprecision(17) << "LBM_RUN_CONTROL max_step=" << max_step
          << " stop_time=" << stop_time
          << " wall_time_limit_s=" << parameters.wall_time_limit_s
          << " wall_check_interval=" << SolverParameters::wall_check_interval
          << " progress_interval=" << parameters.progress_interval << '\n';
}

void RunControl::Prepare(int initial_step, int levels, Real dt) {
  if (!m_window) {
    m_window.emplace(m_parameters, initial_step, levels, dt);
    return;
  }
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      m_window->start == initial_step && m_window->levels == levels &&
          m_window->dt == dt,
      "Restored hierarchy clock differs from the run plan.");
}

void RunControl::StartTimer() { m_wall_start = amrex::second(); }

bool RunControl::ShouldAdvance(LBM3D const& solver) const {
  auto const& plan = m_window->stop;
  AMREX_ALWAYS_ASSERT_WITH_MESSAGE(
      plan.KnownEnd() || solver.Step() < plan.limit,
      "Reached the finest-level int step-count limit before wall time.");
  return solver.Step() < plan.end;
}

bool RunControl::FinishStep(LBM3D const& solver) {
  int const step = solver.Step();
  auto const& plan = m_window->stop;
  bool const reached_end = plan.KnownEnd() && step >= plan.end;
  Real elapsed = 0.0;
  bool reached_wall_limit = false;
  bool const vote = m_observer_vote.has_value() && m_observer.Distributed();
  int result = m_observer_vote.value_or(0);
  bool const check_wall_time =
      SolverParameters::WallTimeCheckDue(m_window->start, step);
  if (!reached_end && m_parameters.wall_time_limit_s > 0.0 && check_wall_time) {
    // FP64 holds every MPI rank code exactly. Share the existing wall poll.
    Real values[] = {amrex::second() - m_wall_start, Real(result)};
    ParallelDescriptor::ReduceRealMax(values, vote ? 2 : 1);
    result = int(values[1]);
    elapsed = values[0];
    reached_wall_limit = elapsed >= m_parameters.wall_time_limit_s;
  } else if (vote) {
    BL_MPI_REQUIRE(MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_INT, MPI_MAX,
                                 ParallelDescriptor::Communicator()));
  }
  if (result > 0)
    m_observer.Rethrow(ParallelDescriptor::Communicator(), result);
  if (result == idle_vote)
    m_every_step_from = m_next_poll;
  bool const report_progress = step - m_window->start == 1 ||
                               step % m_parameters.progress_interval == 0 ||
                               reached_end || reached_wall_limit;
  if (report_progress) {
    Print() << std::setprecision(17) << "LBM STEP " << step << " ends."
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
