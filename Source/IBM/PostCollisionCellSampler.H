#ifndef LBM3D_IBM_POST_COLLISION_CELL_SAMPLER_H_
#define LBM3D_IBM_POST_COLLISION_CELL_SAMPLER_H_

#include <Distribution.H>
#include <PhysicalPopulations.H>

#include <AMReX_GpuContainers.H>

#include <array>
#include <cstddef>
#include <vector>

namespace lbm3d::ibm {

struct PostCollisionCellValues {
  amrex::Real populations[d3q19::ndir];
};

// Cache the current rank's unique valid cells in lexicographic order. Each
// sample decodes one completed AA state, collides all 19 directions on GPU,
// and transfers one FP64 record per requested cell to the host.
class PostCollisionCellSampler {
public:
  PostCollisionCellSampler(DistributionFab const& distribution,
                           std::vector<std::array<int, 3>> requested_cells);

  std::vector<std::array<int, 3>> const& Cells() const noexcept {
    return m_cells;
  }

  void Sample(PhysicalPopulationReader const& physical, amrex::Real tau,
              std::vector<PostCollisionCellValues>& values);

private:
  struct BoxBatch {
    int offset = 0;
    int count = 0;
  };

  DistributionFab const& m_distribution;
  std::vector<std::array<int, 3>> m_cells;
  std::vector<BoxBatch> m_batches;
  std::vector<std::size_t> m_sorted_positions;
  amrex::Gpu::DeviceVector<std::array<int, 3>> m_device_cells;
  amrex::Gpu::DeviceVector<PostCollisionCellValues> m_device_values;
  amrex::Gpu::PinnedVector<PostCollisionCellValues> m_host_values;
};

} // namespace lbm3d::ibm

#endif
