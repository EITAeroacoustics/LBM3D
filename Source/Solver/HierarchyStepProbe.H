#ifndef LBM3D_HIERARCHY_STEP_PROBE_H_
#define LBM3D_HIERARCHY_STEP_PROBE_H_

#if LBM_ENABLE_TEST_HOOKS
namespace lbm3d {
class LBM3D;
namespace test {
// Verification builds only. Set the same nonthrowing observer on every rank
// for the duration of Run. Only completed physical states may be inspected.
inline thread_local void (*hierarchy_step_probe)(int, LBM3D const&) = nullptr;
} // namespace test
} // namespace lbm3d
#endif
#endif
