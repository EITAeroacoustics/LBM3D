#ifndef LBM3D_RUN_CONTROL_H_
#define LBM3D_RUN_CONTROL_H_

#include "SolverParameters.H"
#include <CollectiveCallback.H>
#include <optional>
#include <utility>

namespace lbm3d {

class LBM3D;

namespace detail {

// Package planning and execution share the same absolute coarse-step window.
// Standalone drivers bind it after restoring their initial state.
struct RunWindow {
  RunWindow(SolverParameters const& parameters, int start_step, int count,
            amrex::Real timestep)
      : start(start_step), levels(count), dt(timestep),
        stop(parameters.PlanStop(count, timestep, start_step)) {}
  int start, levels;
  amrex::Real dt;
  StopPlan stop;
};

// Absolute coarse steps, including after a restart. Zero disables sampling.
inline bool FirstOrInterval(int step, int interval) noexcept {
  return interval > 0 && (step == 1 || step % interval == 0);
}

class RunControl {
public:
  explicit RunControl(SolverParameters const& parameters);

  template <class Driver>
  static RunControl& Bind(Driver& driver, RunWindow const& window,
                          int observer_interval, int extra_interval = 0,
                          std::optional<int> every_step_from = std::nullopt) {
    // Keep a single period when one schedule covers both sets of steps.
    if (extra_interval > 0) {
      if (observer_interval == 0 || extra_interval < observer_interval)
        std::swap(observer_interval, extra_interval);
      if (extra_interval % observer_interval == 0)
        extra_interval = 0;
    }
    auto& control = *driver.m_control;
    control.m_window = window;
    control.m_observer_interval = observer_interval;
    control.m_extra_interval = extra_interval;
    control.m_every_step_from = every_step_from;
    return control;
  }
  void Prepare(int initial_step, int levels, amrex::Real dt);
  void StartTimer();
  char const* EndReason() const { return m_window->stop.reason; }
  bool ShouldAdvance(LBM3D const& solver) const;
  bool Polling(int step) const noexcept {
    return m_every_step_from && step >= *m_every_step_from;
  }
  // Called from after_step. Only unanimous completion can rearm polling.
  // All ranks derive the same next step from the absolute run window.
  void PollingComplete(std::optional<int> next) noexcept {
    m_next_poll = next;
    m_observer_vote = idle_vote;
  }
  // FinishStep resolves the result before reporting progress or continuing.
  template <class Callback> void ObserveStep(int step, Callback const& call) {
    if (m_observer_interval != 1 && !Polling(step) &&
        !FirstOrInterval(step, m_observer_interval) &&
        !FirstOrInterval(step, m_extra_interval)) {
      // Distributed() still describes the last capture. No vote this step.
      m_observer_vote.reset();
      return;
    }
    m_observer_vote = 0;
    int const error = m_observer.Capture(
        amrex::ParallelDescriptor::Communicator(), "after_step", step, call);
    if (error)
      m_observer_vote = error;
  }
  // Report progress and return true when the wall clock limit is reached.
  bool FinishStep(LBM3D const& solver);

private:
  CallbackFailure m_observer;
  // Standalone drivers always invoke a registered callback on every step.
  int m_observer_interval = 1;
  int m_extra_interval = 0;
  std::optional<int> m_every_step_from;
  std::optional<int> m_next_poll;
  // MPI_MAX prioritizes positive failure codes over continued polling (0)
  // and accepts the idle vote only when every rank is done.
  static constexpr int idle_vote = -1;
  std::optional<int> m_observer_vote;
  // A wall limit is approximate; polling every four completed steps avoids
  // a collective on every step and can overshoot by at most three steps.
  SolverParameters m_parameters;
  std::optional<RunWindow> m_window;
  amrex::Real m_wall_start = 0.0;
};

} // namespace detail

} // namespace lbm3d

#endif
