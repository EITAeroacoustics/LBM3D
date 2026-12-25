#ifndef LBM3D_IBM_REFLECTED_LOAD_PROBE_H_
#define LBM3D_IBM_REFLECTED_LOAD_PROBE_H_
#if LBM_ENABLE_TEST_HOOKS
#include "ReflectedPopulationGpu.H"
#include "PressurePlan.H"
#include "ReflectedTargetRows.H"

namespace lbm3d::test {
// Optional event markers around local preparation, before AA routing.
inline thread_local void (*return_timing)(bool end) = nullptr;

// Verification builds only. The device view is valid just for this load step.
inline thread_local void (*return_probe)(
    lbm3d::detail::BoundaryPlan<ibm::detail::WallReturn::Job> const&,
    amrex::Gpu::DeviceVector<double> const&) = nullptr;
// Optional diagnostic on the physical target owner. All spans are borrowed
// until the next operation on the same GPU stream.
inline thread_local void (*arrival_probe)(
    lbm3d::detail::BoundaryPlan<ibm::detail::WallReturn::Job> const&,
    ibm::detail::WallReturn::Arrival const*, ibm::RoutedMassView, double const*,
    ibm::PostCollisionCellValues const*, double const*,
    ibm::detail::PressureStress const*) = nullptr;
inline thread_local void (*reflected_load_probe)(
    amrex::Geometry const&, std::vector<ibm::ReflectedSourceKey> const&,
    amrex::Gpu::DeviceVector<ibm::ReflectedPopulationGpu::LoadMoments> const&) =
    nullptr;
} // namespace lbm3d::test
#endif
#endif
