#ifndef LBM3D_IBM_REFLECTED_TARGET_WRITER_H_
#define LBM3D_IBM_REFLECTED_TARGET_WRITER_H_

#include "ReflectedStorage.H"
#include <BoundaryPlan.H>
#include <Distribution.H>
#include <ReflectedTransportData.H>

#include <AMReX_GpuContainers.H>

#include <cstddef>
#include <vector>

namespace lbm3d::ibm {

namespace detail {
class ReflectedSampleIndex;
}

class ReflectedTargetRows;
class ReflectedTargetRoutes;
struct RoutedMassView;
struct PostCollisionCellValues;

// One GPU writer owns each affected AA slot. Source masses are already routed
// to this rank and sorted by the static target-row plan. An untouched direct
// predecessor contributes its volume-weighted postcollision population.
class ReflectedTargetWriter {
public:
  ReflectedTargetWriter(ReflectedTargetRows const& rows,
                        std::vector<case_io::CellIndex> const& sample_cells,
                        DistributionFab const& distribution,
                        std::size_t route_count);
  // Borrowed samples must remain immutable through Apply's device fence.
  enum class Samples { Snapshot, Borrow };
  ReflectedTargetWriter(ReflectedTargetRows const& rows,
                        detail::ReflectedSampleIndex const& sample_cells,
                        DistributionFab const& distribution,
                        std::size_t route_count,
                        Samples mode = Samples::Snapshot);

  void PrepareImplicit(
      amrex::Gpu::DeviceVector<PostCollisionCellValues> const& cell_values);
  void PlanReturn(ReflectedTargetRows const& rows, ReflectedTargetRoutes& extra,
                  detail::ReflectedSampleIndex const& samples,
                  DistributionFab const& state);
  void Apply(DistributionFab& state, RoutedMassView masses,
             RoutedMassView const* correction = nullptr);

  std::size_t TargetSlots() const { return m_jobs.size(); }
  std::size_t TargetBoxes() const { return m_target_boxes; }

  // CUDA extended lambdas require their device record type to be accessible.
  struct SolidSlot {
    case_io::CellIndex cell;
    int local, component;
  };
  struct ReturnRange {
    int first, end;
  };
  struct SlotJob {
    case_io::CellIndex slot_cell{};
    int local_box = 0;
    // Both D3Q19 directions fit in the old component word. The physical
    // sample direction can differ from the AA storage component.
    unsigned char slot_component = 0;
    unsigned char implicit_direction = 0;
    int first_route = 0;
    int end_route = 0;
    // Borrow indexes the sample cell directly. Snapshot indexes the copy.
    int implicit_sample_index = -1;
    double implicit_volume = 0.0;
    double target_volume = 0.0;
  };

  struct ImplicitRequest {
    int sample_index;
    int direction;
    case_io::CellIndex cell;
  };

  void AddStorage(detail::ReflectedStorage& bytes) const {
    bytes.device += detail::PayloadBytes(
        m_device_requests, m_jobs, m_implicit_values, m_return, m_blocked);
    m_first_failure.AddStorage(bytes);
  }

private:
  lbm3d::detail::BoundaryPlan<ReturnRange> m_return;
  lbm3d::detail::BoundaryPlan<SolidSlot> m_blocked;
  Samples m_mode;
  PostCollisionCellValues const* m_borrowed = nullptr;
  std::size_t m_target_boxes = 0;
  lbm3d::detail::BoundaryPlan<ImplicitRequest> m_device_requests;
  detail::FirstFailure<int> m_first_failure;
  std::size_t m_sample_count = 0;
  lbm3d::detail::BoundaryPlan<SlotJob> m_jobs;
  std::size_t m_route_count = 0;
  amrex::Gpu::DeviceVector<double> m_implicit_values;
};

} // namespace lbm3d::ibm

#endif
