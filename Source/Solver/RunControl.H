#ifndef LBM3D_RUN_CONTROL_H_
#define LBM3D_RUN_CONTROL_H_

#include "SolverParameters.H"
#include <CollectiveCallback.H>
#include <optional>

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

class RunControl {
public:
  explicit RunControl(SolverParameters const& parameters);

  template <class Driver>
  static void Bind(Driver& driver, RunWindow const& window) {
    driver.m_control->m_window = window;
  }
  void Prepare(int initial_step, int levels, amrex::Real dt);
  void StartTimer();
  char const* EndReason() const { return m_window->stop.reason; }
  bool ShouldAdvance(LBM3D const& solver) const;
  // FinishStep resolves the result before reporting progress or continuing.
  template <class Callback> void ObserveStep(int step, Callback const& call) {
    m_observer_code = m_observer.Capture(
        amrex::ParallelDescriptor::Communicator(), "after_step", step, call);
  }
  // Report progress and return true when the wall clock limit is reached.
  bool FinishStep(LBM3D const& solver) const;

private:
  CallbackFailure m_observer;
  int m_observer_code = 0;
  // A wall limit is approximate; polling every four completed steps avoids
  // a collective on every step and can overshoot by at most three steps.
  SolverParameters m_parameters;
  std::optional<RunWindow> m_window;
  amrex::Real m_wall_start = 0.0;
};

} // namespace detail

} // namespace lbm3d

#endif
