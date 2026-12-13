#ifndef LBM3D_IBM_REFLECTED_POPULATION_GATHER_H_
#define LBM3D_IBM_REFLECTED_POPULATION_GATHER_H_

#include "PostCollisionCellSampler.H"

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

namespace lbm3d::ibm {

// A reflected source also needs postcollision values at the neighbors in its
// gradient stencil. Resolve those cells against the solver's current mapping,
// not the preprocessing rank layout. Request each remote cell once and send
// only requested directions through pinned host buffers. Device results follow
// Cells() and are valid until the next Gather on the same stream. Only
// requested directions are defined in remote cell values.
class ReflectedPopulationGather {
public:
  using CellIndex = std::array<int, 3>;
  struct DirectionRequest {
    CellIndex cell;
    int direction;
  };

  ReflectedPopulationGather(DistributionFab const& distribution,
                            std::vector<DirectionRequest> requested_values);

  std::vector<CellIndex> const& Cells() const noexcept { return m_cells; }

  amrex::Gpu::DeviceVector<PostCollisionCellValues> const&
  Gather(PhysicalPopulationReader const& physical, amrex::Real tau);

  // Public device records for CUDA extended lambdas.
  struct DirectionSlot {
    int cell;
    int direction;
  };
  struct LocalCopy {
    int source;
    int target;
  };

private:
  std::vector<CellIndex> m_cells;
  std::unique_ptr<PostCollisionCellSampler> m_sampler;
  amrex::Gpu::DeviceVector<LocalCopy> m_local;
  amrex::Gpu::DeviceVector<DirectionSlot> m_pack, m_unpack;
  amrex::Gpu::DeviceVector<PostCollisionCellValues> m_values;
  amrex::Gpu::DeviceVector<double> m_device_send, m_device_receive;
  amrex::Gpu::PinnedVector<double> m_send_values, m_receive_values;
  std::vector<int> m_send_counts, m_send_displacements;
  std::vector<int> m_receive_counts, m_receive_displacements;
};

} // namespace lbm3d::ibm

#endif
