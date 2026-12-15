#ifndef LBM3D_IBM_REFLECTED_TARGET_WRITER_H_
#define LBM3D_IBM_REFLECTED_TARGET_WRITER_H_

#include <Distribution.H>
#include <ReflectedTransportData.H>

#include <AMReX_GpuContainers.H>

#include <cstddef>
#include <vector>

namespace lbm3d::ibm {

class ReflectedTargetRows;
struct PostCollisionCellValues;

// One GPU writer owns each affected AA slot. Source masses are already routed
// to this rank and sorted by the static target-row plan. An untouched direct
// predecessor contributes its volume-weighted postcollision population.
class ReflectedTargetWriter {
public:
  using Key = std::array<int, 4>;
  using Masses = amrex::Gpu::DeviceVector<double>;
  ReflectedTargetWriter(ReflectedTargetRows const& rows,
                        std::vector<case_io::CellIndex> const& sample_cells,
                        DistributionFab const& distribution,
                        std::size_t route_count, bool wall_guard = false,
                        std::vector<Key>* keys = nullptr, bool assemble = true);

  amrex::Gpu::DeviceVector<double>& RouteMassBuffer() { return m_route_masses; }
  void PrepareImplicit(
      amrex::Gpu::DeviceVector<PostCollisionCellValues> const& cell_values);
  // Assemble in physical direction order before the unique AA write.
  void Assemble(Masses& mass) const;
  void Apply(DistributionFab& state, Masses const* prepared = nullptr);
  template <bool prepared>
  void Store(DistributionFab& state, double const* masses);

  std::size_t TargetSlots() const { return m_jobs.size(); }
  std::size_t TargetBoxes() const { return m_target_boxes; }

  // CUDA extended lambdas require their device record type to be accessible.
  struct SlotJob {
    case_io::CellIndex slot_cell{};
    int local_box = 0;
    int slot_component = 0;
    int first_route = 0;
    int end_route = 0;
    int implicit_sample_index = -1;
    double implicit_volume = 0.0;
    double target_volume = 0.0;
    double rest_weight = 0.0;
  };

  struct ImplicitRequest {
    int sample_index;
    int direction;
    case_io::CellIndex cell;
  };

private:
  std::size_t m_target_boxes = 0;
  bool m_wall_guard;
  std::vector<ImplicitRequest> m_implicit_requests;
  amrex::Gpu::DeviceVector<ImplicitRequest> m_device_requests;
  amrex::Gpu::DeviceVector<int> m_first_failure;
  std::size_t m_sample_count = 0;
  amrex::Gpu::PinnedVector<int> m_host_failure;
  amrex::Gpu::DeviceVector<SlotJob> m_jobs;
  amrex::Gpu::DeviceVector<double> m_route_masses;
  amrex::Gpu::DeviceVector<double> m_implicit_values;
};

} // namespace lbm3d::ibm

#endif
