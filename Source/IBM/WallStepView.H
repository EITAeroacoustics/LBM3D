#ifndef LBM3D_WALL_STEP_VIEW_H_
#define LBM3D_WALL_STEP_VIEW_H_
#include "CurvedWallSampler.H"
#include "ReflectedPopulationGpu.H"
#include "ReflectedTransportCorrection.H"
namespace lbm3d::ibm {
class WallFeedback;
// Read-only view into the current Prepare call. Source records follow
// ReflectedPopulationGpu::Sources, targets follow local package stencils.
struct WallStepView {
  ReflectedPopulationGpu const& transport;
  amrex::Gpu::DeviceVector<CurvedWallSampler::Target> const& targets;
  WallFeedback const* feedback = nullptr;
#if LBM_ENABLE_TEST_HOOKS
  CurvedWallSampler const* sampler = nullptr;
#endif
  static WallStepView Enable(ReflectedTransportCorrection& correction);
};
} // namespace lbm3d::ibm
#endif
