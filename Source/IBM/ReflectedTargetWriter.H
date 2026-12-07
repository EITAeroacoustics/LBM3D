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
  ReflectedTargetWriter(ReflectedTargetRows const& rows,
                        std::vector<case_io::CellIndex> const& sample_cells,
                        DistributionFab const& distribution,
                        std::size_t route_count);

  void Prepare(std::vector<double> const& route_masses,
               std::vector<PostCollisionCellValues> const& cell_values);
  void Apply(DistributionFab& state) const;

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

private:
  struct ImplicitRequest {
    int sample_index;
    int direction;
    case_io::CellIndex cell;
  };

  std::vector<ImplicitRequest> m_implicit_requests;
  std::size_t m_sample_count = 0;
  amrex::Gpu::PinnedVector<double> m_host_implicit_values;
  amrex::Gpu::DeviceVector<SlotJob> m_jobs;
  amrex::Gpu::DeviceVector<double> m_route_masses;
  amrex::Gpu::DeviceVector<double> m_implicit_values;
};

} // namespace lbm3d::ibm

#endif
