#ifndef LBM3D_RUN_CONTROL_H_
#define LBM3D_RUN_CONTROL_H_

#include "SolverParameters.H"
#include <CollectiveCallback.H>
#include <LBM3D.H>
#include <functional>
#include <optional>
#include <utility>

namespace lbm3d::detail {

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
  static void Bind(Driver& driver, RunWindow const& window,
                   int observer_interval, int extra_interval = 0,
                   std::optional<int> every_step_from = std::nullopt) {
    // Keep a single period when one schedule covers both sets of steps.
    if (extra_interval > 0) {
      if (observer_interval == 0 || extra_interval < observer_interval)
        std::swap(observer_interval, extra_interval);
      if (extra_interval % observer_interval == 0)
        extra_interval = 0;
    }
    driver.m_control->m_window = window;
    driver.m_control->m_observer_interval = observer_interval;
    driver.m_control->m_extra_interval = extra_interval;
    driver.m_control->m_every_step_from = every_step_from;
  }

  // The driver supplies one complete coarse step, including any subcycling
  // and restriction. Callbacks see its native state only at these boundaries.
  template <class State, class Advance>
  char const* Run(LBM3D const& coarse, int levels, State const& state,
                  std::function<void(State const&)> const& after_init,
                  std::function<void(State const&)> const& after_step,
                  Advance const& advance) {
    Prepare(coarse.Step(), levels, coarse.TimeStep());
    if (after_init) {
      CollectiveCallback(amrex::ParallelDescriptor::Communicator(),
                         "after_init", coarse.Step(),
                         [&] { after_init(state); });
    }
    StartTimer();
    while (ShouldAdvance(coarse)) {
      advance();
      // A skipped callback has no vote. Zero is a successful local vote.
      std::optional<int> observer_code;
      if (after_step && ObserverDue(coarse.Step())) {
        observer_code = m_observer.Capture(
            amrex::ParallelDescriptor::Communicator(), "after_step",
            coarse.Step(), [&] { after_step(state); });
      }
      if (FinishStep(coarse, observer_code))
        return "wall_time";
    }
    return m_window->stop.reason;
  }

private:
  void Prepare(int initial_step, int levels, amrex::Real dt);
  void StartTimer();
  bool ShouldAdvance(LBM3D const& solver) const;
  bool ObserverDue(int step) const {
    return m_observer_interval == 1 ||
           (m_every_step_from && step >= *m_every_step_from) ||
           FirstOrInterval(step, m_observer_interval) ||
           FirstOrInterval(step, m_extra_interval);
  }
  // Resolve any vote before reporting progress or continuing.
  bool FinishStep(LBM3D const& solver, std::optional<int> observer_code) const;

  CallbackFailure m_observer;
  // Standalone drivers always invoke a registered callback on every step.
  int m_observer_interval = 1;
  int m_extra_interval = 0;
  std::optional<int> m_every_step_from;
  // A wall limit is approximate; polling every four completed steps avoids
  // a collective on every step and can overshoot by at most three steps.
  SolverParameters m_parameters;
  std::optional<RunWindow> m_window;
  amrex::Real m_wall_start = 0.0;
};

} // namespace lbm3d::detail

#endif
