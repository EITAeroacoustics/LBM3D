#ifndef LBM3D_STEP_OBSERVER_H_
#define LBM3D_STEP_OBSERVER_H_

#include <vector>

namespace lbm3d {

class LBM3D;

// Read-only application extension. The driver owns the levels. Acquire
// physical readers anew on each call and complete all device reads before
// returning. All ranks, including ranks without local points, participate
// in the same registration order. Never advance or modify the AA state.
class StepObserver {
public:
  using Levels = std::vector<LBM3D const*>;
  virtual ~StepObserver() = default;

  // Called once on initialized or restored levels, including a zero-step run.
  virtual void Initialize(Levels const&) {}
  // Exactly once after a complete coarse step, with all levels synchronized.
  virtual void AfterStep(Levels const& levels) = 0;
  // Flush committed output before the checkpoint is published. A failure
  // must be propagated across ranks before any further collective operation.
  virtual void BeforeCheckpoint(Levels const&) {}
  // Called after the final checkpoint and state checks, before driver teardown.
  virtual void Finish(Levels const&) {}
};

} // namespace lbm3d

#endif
