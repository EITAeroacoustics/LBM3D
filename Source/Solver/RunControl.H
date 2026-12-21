#ifndef LBM3D_RUN_CONTROL_H_
#define LBM3D_RUN_CONTROL_H_

#include "SolverParameters.H"
#include <CollectiveCallback.H>

namespace lbm3d {

class LBM3D;

namespace detail {

class RunControl {
public:
  explicit RunControl(SolverParameters const& parameters);

  void Start(int initial_step, int levels, amrex::Real dt);
  char const* EndReason() const { return m_plan.reason; }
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
  StopPlan m_plan{};
  int m_initial_step = 0;
  int m_max_step;
  amrex::Real m_stop_time;
  amrex::Real m_wall_time_limit_s;
  int m_progress_interval;
  amrex::Real m_wall_start = 0.0;
};

} // namespace detail

} // namespace lbm3d

#endif
