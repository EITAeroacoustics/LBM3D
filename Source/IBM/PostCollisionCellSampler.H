#ifndef LBM3D_IBM_POST_COLLISION_CELL_SAMPLER_H_
#define LBM3D_IBM_POST_COLLISION_CELL_SAMPLER_H_

#include "ReflectedStorage.H"
#include <Distribution.H>
#include <D3Q19.H>

#include <AMReX_GpuContainers.H>

#include <array>
#include <cstddef>
#include <map>
#include <vector>

namespace lbm3d {

class PhysicalPopulationReader;

} // namespace lbm3d

namespace lbm3d::ibm {

struct PostCollisionCellValues {
  amrex::Real populations[d3q19::ndir];
};

// Cache the current rank's unique valid cells in lexicographic order. Each
// sample decodes one completed AA state, collides all 19 directions on GPU,
// and returns device values in Cells() order on the current stream.
// Sampled cells must have no additional collision source beyond BGK/Guo.
class PostCollisionCellSampler {
public:
  PostCollisionCellSampler(DistributionFab const& distribution,
                           std::vector<std::array<int, 3>> requested_cells);

  std::vector<std::array<int, 3>> const& Cells() const noexcept {
    return m_cells;
  }

  // For the gather plan, slot -1-i writes consumer[i]. Nonnegative
  // slots address the returned export buffer. Slots are unique per cell.
  // Both outputs stay valid on this stream until the next sample.
  using Values = amrex::Gpu::DeviceVector<PostCollisionCellValues>;
  using Slots = std::map<std::array<int, 3>, int>;
  PostCollisionCellSampler(DistributionFab const& distribution,
                           Slots const& slots, std::size_t exports);
  Values const& Sample(PhysicalPopulationReader const& physical,
                       amrex::Real tau, Values* consumer = nullptr);

  void AddStorage(detail::ReflectedStorage& bytes) const {
    bytes.host += detail::PayloadBytes(m_cells);
    bytes.device += detail::PayloadBytes(m_sorted_positions, m_device_cells,
                                         m_device_local_boxes, m_device_values);
  }

private:
  void Bind(Slots const* slots, std::size_t stored);
  std::size_t m_required_rows = 0;

  DistributionFab const& m_distribution;
  std::vector<std::array<int, 3>> m_cells;
  amrex::Gpu::DeviceVector<int> m_sorted_positions;
  amrex::Gpu::DeviceVector<std::array<int, 3>> m_device_cells;
  amrex::Gpu::DeviceVector<int> m_device_local_boxes;
  amrex::Gpu::DeviceVector<PostCollisionCellValues> m_device_values;
};

} // namespace lbm3d::ibm

#endif
