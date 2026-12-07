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
// only its requested directions over MPI; the local GPU-to-host sampler still
// stages all 19 directions per cell. Returned cells follow Cells(); only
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

  std::vector<PostCollisionCellValues> const&
  Gather(PhysicalPopulationReader const& physical, amrex::Real tau);

private:
  std::vector<CellIndex> m_cells;
  std::vector<int> m_cell_direction_masks;
  std::vector<std::size_t> m_local_positions;
  std::vector<std::size_t> m_local_sample_indices;
  std::vector<std::size_t> m_remote_positions;
  std::vector<int> m_outgoing_offsets;
  std::vector<int> m_incoming_offsets;
  std::vector<int> m_incoming_direction_masks;
  std::vector<int> m_send_value_offsets;
  std::vector<int> m_receive_value_offsets;
  std::vector<int> m_send_counts;
  std::vector<int> m_send_displacements;
  std::vector<int> m_receive_counts;
  std::vector<int> m_receive_displacements;
  std::vector<std::size_t> m_incoming_sample_indices;
  std::unique_ptr<PostCollisionCellSampler> m_sampler;
  std::vector<PostCollisionCellValues> m_local_values;
  std::vector<PostCollisionCellValues> m_values;
  std::vector<double> m_send_values;
  std::vector<double> m_receive_values;
};

} // namespace lbm3d::ibm

#endif
