#ifndef LBM3D_LEVEL_STEP_OBSERVER_H_
#define LBM3D_LEVEL_STEP_OBSERVER_H_
#if LBM_ENABLE_TEST_HOOKS
#include <functional>
namespace lbm3d {
class LBM3D;
// Validation only. Called after the parent has filled the child interface,
// or after restriction for level zero. Other levels may be out of phase.
inline thread_local std::function<void(int, LBM3D const&)> level_step_observer;
} // namespace lbm3d
#endif
#endif
